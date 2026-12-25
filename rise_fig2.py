"""
rise.py

Plots the evolution of the X-ray power-law index together with
multiwavelength (NIR/H/K-band and radio) data during outburst rise for
several black-hole X-ray binaries, reproducing the layout of Kalemci et al. (2013),
and newly adding MAXI J1820+070 to the bottom panel.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import readsav
import matplotlib.ticker
import string
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

# ---------------- STYLE SETTINGS (rise.py ile aynı; buradan düzenle) ----------------
plt.rcParams['font.family']      = 'STIXGeneral'
plt.rcParams['mathtext.fontset'] = 'stix'

YLABEL_FS  = 22   # y-axis titles (sol + sağ eksenler)
XLABEL_FS  = 22    # x-axis title
YTICK_FS   = 20    # y tick numbers
XTICK_FS   = 20  # x tick numbers
PANEL_FS   = 32    # a, b, c ... harfleri
ANNOT_FS   = 22    # panel içi kaynak adı (örn. "GX 339-4 2005")
LEG_FS     = 17    # panel içi mini legend yazıları
LEG_MS     = 9     # mini legend sembol boyutu
SPINE_LW   = 1.5
YTICK_LEN       = 15
YTICK_LEN_MINOR = 8
XTICK_LEN       = 5
XTICK_LEN_MINOR = 3
TICK_W          = 1.8
TICK_W_MINOR    = 1.2

MSIZE          = 11   # marker size (X-ray & IR)
MSIZE_RADIO    = 11   # radio errorbar marker size
MSIZE_RADIO_P7 = 140  # radio scatter size (s) for Panel 7
ELW   = 0.8           # errorbar çizgi kalınlığı
MEW   = 1.2           # içi boş marker kenar kalınlığı
VLINE_LW = 1.2        # kesikli dikey çizgi

# Ortak kirpma kutusu (inc): iki dosyada AYNI olmali -> PNG'ler piksel olarak ayni boyutta cikar
from matplotlib.transforms import Bbox
SAVE_BBOX = Bbox([[0.65, 0.40], [12.05, 23.75]])

# Şekil boyutu (büyük fontlar için büyütüldü, rise.py'deki gibi panel başına ~3.4 inç)
FIG_W   = 13   # decay.py ile AYNI olmali
PANEL_H = 3.4
# İçeri bakan sağ radyo ekseni: tick yazıları ve eksen başlığı konumu (gerekirse ayarla)
RADIO_TICK_PAD = -36
RADIO_LABELPAD = -60
RIGHT_LABEL_FS = 18   # sağ eksenlerin başlık boyutu (mag H/K ve R. Flux)
RIGHT_TICK_FS  = 17   # sağ eksenlerin tick sayı boyutu (mag ve radyo)
SHOW_PANEL_LABELS = False   # True yaparsan rise.py gibi a,b,c... harfleri eklenir
# ------------------------------------------------------------------------------------

# Colors
COLOR_XRAY = "black"        
COLOR_IR = "red"            
COLOR_RADIO = "blue"        

# Common X-axis range and ticks for Panels 1-6
XR = (-10, 20)  
XTICKS = np.arange(-10, 20, 5)  

# Dedicated X-axis range and ticks ONLY for MAXI J1820+070 (Panel 7)
XR_MAXI = (-10, 20)              
XTICKS_MAXI = np.arange(-10, 21, 5)


# ─── MAXI J1820+070 Paths ─────────────────────────────────────────────────────
MODEL_FILES = {
    "hard":       "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hard_98.txt",
    "hims":       "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hims_99.txt",
    "hims_decay": "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hims_decay_101.txt",
    "soft":       "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_soft_95.txt",
    "hard_decay": "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hard_decay_104.txt",
    "hims_decay2":"/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hims_decay_105.txt",
    "soft2":      "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_soft_106.txt",
}
MAG_FILE = "/cdata1/senaozgur/nicer/MAXIJ1820p070/optic_data/K_MAXIJ1820.txt"
RADIO_FILE = "/cdata1/senaozgur/nicer/MAXIJ1820p070/radio_data/amila_radioflux.txt"
MJD_TRANSITION = 58297


# ─── Helper Functions ─────────────────────────────────────────────────────────
def _restore(relpath):
    path = os.path.expanduser(relpath)
    return readsav(path)

def _unwrap(val):
    while isinstance(val, np.ndarray) and val.size == 1 and (val.dtype == object or val.dtype.names is not None):
        val = val.flat[0]
    return val

def _field(struct, name, index=None):
    if index is not None:
        struct = struct[index]
    struct = _unwrap(struct)
    val = struct[name]
    return _unwrap(val)

def _unwrap_arr(val):
    if val is None:
        return np.array([])
    curr = np.squeeze(val)
    while isinstance(curr, np.ndarray) and (curr.ndim == 0 or (curr.dtype == object and curr.size == 1)):
        curr = curr.flat[0]
    return np.atleast_1d(curr)

def _get_y_yerr(arr, target_len=None):
    arr = np.asarray(arr)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim <= 1:
        return arr, None
    s = arr.shape
    if target_len is not None:
        if s[0] == target_len and s[1] != target_len:
            y, yerr = arr[:, 0], arr[:, 1] if s[1] > 1 else None
        elif s[1] == target_len and s[0] != target_len:
            y, yerr = arr[0, :], arr[1, :] if s[0] > 1 else None
        elif s[0] == 2:
            y, yerr = arr[0, :], arr[1, :]
        else:
            y, yerr = arr[:, 0], arr[:, 1]
    else:
        if s[0] == 2:
            y, yerr = arr[0, :], arr[1, :]
        else:
            y, yerr = arr[:, 0], arr[:, 1]

    if yerr is not None:
        yerr = np.abs(yerr)
    return y, yerr

def _extract_radio_sub(rflux, indices, n_total):
    rflux = np.squeeze(rflux)
    if rflux.ndim == 1:
        return rflux[indices]
    if rflux.shape[0] == n_total:
        return rflux[indices, :]
    elif rflux.shape[1] == n_total:
        return rflux[:, indices]
    elif rflux.shape[0] == 2:
        return rflux[:, indices]
    else:
        return rflux[indices, :]

def _get_h_band(oir, ttrans0):
    if oir is None:
        return np.array([]), np.array([])

    def _get_f(struct, possible_names):
        if not hasattr(struct, "dtype") or struct.dtype is None or struct.dtype.names is None:
            if isinstance(struct, dict):
                k_map = {str(k).lower(): k for k in struct.keys()}
                for name in possible_names:
                    if name.lower() in k_map:
                        return struct[k_map[name.lower()]]
            return None

        names_lower = {n.lower(): n for n in struct.dtype.names}
        for name in possible_names:
            if name.lower() in names_lower:
                return struct[names_lower[name.lower()]]
        return None

    curr = _unwrap(oir)

    hd_direct = _get_f(curr, ["hdates", "h_dates", "hdats", "ir_dates", "irdates"])
    hm_direct = _get_f(curr, ["hmag", "h_mag", "irmag", "ir_mag"])

    if hd_direct is not None and hm_direct is not None:
        hd = _unwrap_arr(hd_direct).astype(float) - ttrans0
        hm = _unwrap_arr(hm_direct).astype(float)
        return hd, hm

    band_arr = _get_f(curr, ["band", "filter", "b"])
    dates_arr = _get_f(curr, ["dates", "date", "xdates", "time", "t"])
    mag_arr = _get_f(curr, ["mag", "m", "magnitude"])

    if band_arr is not None and dates_arr is not None and mag_arr is not None:
        band_flat = _unwrap_arr(band_arr).flatten()
        dates_flat = _unwrap_arr(dates_arr).flatten()
        mag_sq = np.squeeze(_unwrap_arr(mag_arr))
        if mag_sq.ndim == 2:
            if mag_sq.shape[0] == len(dates_flat):
                mag_flat = mag_sq[:, 0]
            elif mag_sq.shape[1] == len(dates_flat):
                mag_flat = mag_sq[0, :]
            else:
                mag_flat = mag_sq[:, 0]
        else:
            mag_flat = mag_sq.flatten()

        h_dates, h_mags = [], []
        min_len = min(len(band_flat), len(dates_flat), len(mag_flat))
        for i in range(min_len):
            b = band_flat[i]
            b_str = b.decode("utf-8", errors="ignore").strip().upper() if isinstance(b, (bytes, np.bytes_)) else str(b).strip().upper()
            if b_str in ["H", "1", "H-BAND", "H_BAND"]:
                h_dates.append(float(dates_flat[i]) - ttrans0)
                h_mags.append(float(mag_flat[i]))
        return np.array(h_dates), np.array(h_mags)

    if isinstance(curr, np.ndarray) and curr.dtype == object:
        h_dates, h_mags = [], []
        for elem in curr.flat:
            b = _get_f(elem, ["band", "filter", "b"])
            d = _get_f(elem, ["dates", "date", "xdates", "time", "t"])
            m = _get_f(elem, ["mag", "m", "magnitude"])
            if b is not None and d is not None and m is not None:
                b_val = b.item() if hasattr(b, "item") else b
                b_str = b_val.decode("utf-8", errors="ignore").strip().upper() if isinstance(b_val, (bytes, np.bytes_)) else str(b_val).strip().upper()
                if b_str in ["H", "1", "H-BAND", "H_BAND"]:
                    h_dates.append(float(d.item() if hasattr(d, "item") else d) - ttrans0)
                    h_mags.append(float(m.item() if hasattr(m, "item") else m))
        return np.array(h_dates), np.array(h_mags)

    return np.array([]), np.array([])

def _add_outward_right_axis(ax, offset=1.0):
    ax2 = ax.twinx()
    ax2.spines["right"].set_position(("axes", offset))
    ax2.set_frame_on(True)
    ax2.patch.set_visible(False)
    return ax2

def _panel_axes(fig, x0, xe, y0, y1):
    return fig.add_axes([x0, y0, xe - x0, y1 - y0])

from matplotlib.ticker import MaxNLocator
def apply_axes_style(ax, ax_mag=None, ax_radio=None, show_xlabel=False):
    """rise.py ile aynı görünüm: kalın spine, içe bakan tick'ler, büyük STIX yazılar."""
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_LW)
        spine.set_color('black')

    ax.tick_params(axis='x', which='major', direction='in', top=True, bottom=True,
                   length=XTICK_LEN, width=TICK_W, labelsize=XTICK_FS, pad=8,
                   color='black', labelcolor='black', labelbottom=show_xlabel)
    ax.tick_params(axis='x', which='minor', direction='in', top=True, bottom=True,
                   length=XTICK_LEN_MINOR, width=TICK_W_MINOR, color='black')

    right_ticks = ax_mag is None   # sağ eksen yoksa sağda da tick göster
    ax.tick_params(axis='y', which='major', direction='in', left=True, right=right_ticks,
                   length=YTICK_LEN, width=TICK_W, labelsize=YTICK_FS, pad=8,
                   color='black', labelcolor='black')
    ax.tick_params(axis='y', which='minor', direction='in', left=True, right=right_ticks,
                   length=YTICK_LEN_MINOR, width=TICK_W_MINOR, color='black')
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))

    if ax_mag is not None:
        ax_mag.spines["right"].set_linewidth(SPINE_LW)
        ax_mag.spines["right"].set_color(COLOR_IR)
        ax_mag.spines["right"].set_position(("axes", 1.0))
        ax_mag.yaxis.set_ticks_position('right')
        ax_mag.yaxis.set_label_position('right')
        ax_mag.tick_params(axis='y', which='major', direction='out', length=YTICK_LEN,
                           width=TICK_W, labelsize=RIGHT_TICK_FS, pad=8, colors=COLOR_IR)
        ax_mag.tick_params(axis='y', which='minor', direction='out', length=YTICK_LEN_MINOR,
                           width=TICK_W_MINOR, colors=COLOR_IR)
        ax_mag.yaxis.set_minor_locator(AutoMinorLocator(3))
        ax_mag.yaxis.set_major_locator(MaxNLocator(nbins=3))

    if ax_radio:
        ax_radio.spines["right"].set_linewidth(SPINE_LW)
        ax_radio.spines["right"].set_color(COLOR_RADIO)
        ax_radio.spines["right"].set_position(("axes", 1.0))
        ax_radio.yaxis.set_ticks_position('right')
        ax_radio.yaxis.set_label_position('right')
        ax_radio.tick_params(axis='y', which='major', direction='in', pad=RADIO_TICK_PAD,
                             length=YTICK_LEN, width=TICK_W, labelsize=RIGHT_TICK_FS, colors=COLOR_RADIO)
        ax_radio.tick_params(axis='y', which='minor', direction='in',
                             length=YTICK_LEN_MINOR, width=TICK_W_MINOR, colors=COLOR_RADIO)
        ax_radio.yaxis.set_minor_locator(AutoMinorLocator(2))


def plind_mw(ps=False, bw=False):
    x0, xe = 0.12, 0.84
    fig = plt.figure(figsize=(FIG_W, 7 * PANEL_H))

    # Calculate zero-gap panel boundaries smoothly across all 7 panels
    y_bottom, y_top = 0.05, 0.99
    h = (y_top - y_bottom) / 7.0

    y7_0, y7_1 = y_bottom, y_bottom + h
    y6_0, y6_1 = y7_1, y7_1 + h
    y5_0, y5_1 = y6_1, y6_1 + h
    y4_0, y4_1 = y5_1, y5_1 + h
    y3_0, y3_1 = y4_1, y4_1 + h
    y2_0, y2_1 = y3_1, y3_1 + h
    y1_0, y1_1 = y2_1, y2_1 + h

    # Panel 1: 4U 1543-47
    ax1 = _panel_axes(fig, x0, xe, y1_0, y1_1)
    ax1.set_xlim(XR)
    ax1.set_xticks(XTICKS)
    ax1.set_ylim(1.45, 2.55)
    ax1.set_ylabel(r"Γ", fontsize=YLABEL_FS)
    ax1.axvline(1110.0, linestyle="--", color="black", linewidth=VLINE_LW)
    
    ax1.text(-8, 1.8, "4U 1543-47", fontsize=ANNOT_FS, va="center")

    x_sym, x_txt = 12.8, 13.5
    y_coords = [2.44, 2.32, 2.20, 2.08, 1.96]

    ax1.plot(x_sym, y_coords[0], "o", color=COLOR_XRAY, markersize=LEG_MS)
    ax1.text(x_txt, y_coords[0], r"RXTE Γ", color=COLOR_XRAY, fontsize=LEG_FS, va="center")

    ax1.plot(x_sym, y_coords[1], "o", color=COLOR_IR, markersize=LEG_MS)
    ax1.text(x_txt, y_coords[1], "SMARTS NIR", color=COLOR_IR, fontsize=LEG_FS, va="center")

    ax1.plot(x_sym, y_coords[2], "o", mfc="none", mec=COLOR_RADIO, markersize=LEG_MS, markeredgewidth=MEW)
    ax1.text(x_txt, y_coords[2], "ATCA, 4.8 GHz", color=COLOR_RADIO, fontsize=LEG_FS, va="center")

    ax1.plot(x_sym, y_coords[3], "^", mfc="none", mec=COLOR_RADIO, markersize=LEG_MS, markeredgewidth=MEW)
    ax1.text(x_txt, y_coords[3], "ATCA, 8.64 GHz", color=COLOR_RADIO, fontsize=LEG_FS, va="center")

    apply_axes_style(ax1, None, None, show_xlabel=False)

    # Panel 2: XTE J1550-564
    ax2 = _panel_axes(fig, x0, xe, y2_0, y2_1)
    s = _restore("/cdata1/senaozgur/hysteris_paper/outstr1550r.sav")
    inpstr = s["outstr1550r"]
    ttrans0 = np.atleast_1d(_field(inpstr, "ttrans"))[0] - 6.0
    da1 = _field(inpstr, "xdates") - ttrans0
    y1, y1_err = _get_y_yerr(_field(inpstr, "ind"), len(da1))
    hdates, hmag = _get_h_band(_field(inpstr, "oirinfo"), ttrans0)

    radinfo = _field(inpstr, "radinfo")
    rdat = np.squeeze(radinfo["dates"]) - ttrans0
    freq = np.squeeze(radinfo["freq"])
    yy48 = np.where(freq == 4.8)[0]
    xx84 = np.where(freq == 8.64)[0]
    rflux = np.squeeze(radinfo["flux"])
    sub48 = _extract_radio_sub(rflux, yy48, len(rdat))
    sub84 = _extract_radio_sub(rflux, xx84, len(rdat))
    r48_y, r48_err = _get_y_yerr(sub48, len(yy48))
    r84_y, r84_err = _get_y_yerr(sub84, len(xx84))

    ax2.errorbar(da1, y1, yerr=y1_err, fmt="o", color=COLOR_XRAY, markersize=MSIZE, capsize=0, elinewidth=ELW)
    ax2.set_xlim(XR)
    ax2.set_xticks(XTICKS)
    ax2.set_ylim(1.45, 2.55)
    ax2.set_ylabel(r"Γ", fontsize=YLABEL_FS)
    ax2.text(-8, 2.0, "XTE J1550-564", fontsize=ANNOT_FS)
    ax2.axvline(0.0, linestyle="--", color="black", linewidth=VLINE_LW)

    ax2h = ax2.twinx()
    ax2h.set_ylim(14.5, 13.3)
    ax2h.set_ylabel("mag H", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
    if len(hdates) > 0:
        ax2h.plot(hdates, hmag, "o", color=COLOR_IR, markersize=MSIZE)

    ax2r = _add_outward_right_axis(ax2, offset=1.0)
    ax2r.set_ylim(4.2, 8.9)
    ax2r.set_ylabel("R. Flux (mJy)", color=COLOR_RADIO, labelpad=RADIO_LABELPAD, fontsize=RIGHT_LABEL_FS)
    ax2r.errorbar(rdat[yy48], r48_y, yerr=r48_err, fmt="o", mfc="none", mec=COLOR_RADIO, ecolor=COLOR_RADIO, ms=MSIZE_RADIO, capsize=0, elinewidth=ELW, markeredgewidth=MEW)
    ax2r.errorbar(rdat[xx84], r84_y, yerr=r84_err, fmt="^", mfc="none", mec=COLOR_RADIO, ecolor=COLOR_RADIO, ms=MSIZE_RADIO, capsize=0, elinewidth=ELW, markeredgewidth=MEW)
    apply_axes_style(ax2, ax2h, ax2r, show_xlabel=False)

    # Panel 4 (üstten): GX 339-4, 2005
    ax3 = _panel_axes(fig, x0, xe, y4_0, y4_1)
    s = _restore("/cdata1/senaozgur/hysteris_paper/outstrgx05r.sav")
    inpstr = s["outstrgx05r"]
    ttrans0 = np.atleast_1d(_field(inpstr, "ttrans"))[0] - 10.0
    da1 = _field(inpstr, "xdates") - ttrans0
    y1, y1_err = _get_y_yerr(_field(inpstr, "ind"), len(da1))
    hdates, hmag = _get_h_band(_field(inpstr, "oirinfo"), ttrans0)

    ax3.errorbar(da1, y1, yerr=y1_err, fmt="o", color=COLOR_XRAY, markersize=MSIZE, capsize=0, elinewidth=ELW)
    ax3.set_xlim(XR)
    ax3.set_xticks(XTICKS)
    ax3.set_ylim(1.45, 2.8)
    ax3.set_ylabel(r"Γ", fontsize=YLABEL_FS)
    ax3.text(-8, 1.9, "GX 339-4 2005", fontsize=ANNOT_FS)
    ax3.axvline(0.0, linestyle="--", color="black", linewidth=VLINE_LW)

    ax3h = ax3.twinx()
    ax3h.set_ylim(14.5, 12.1)
    ax3h.set_yticks([15.0, 14.0, 13.0])
    ax3h.set_ylabel("mag H", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
    if len(hdates) > 0:
        ax3h.plot(hdates, hmag, "o", color=COLOR_IR, markersize=MSIZE)
    apply_axes_style(ax3, ax3h, show_xlabel=False)

    # Panel 5 (üstten): GX 339-4, 2007
    ax4 = _panel_axes(fig, x0, xe, y5_0, y5_1)
    s = _restore("/cdata1/senaozgur/hysteris_paper/outstrgx07r.sav")
    inpstr = s["outstrgx07r"]
    ttrans0 = np.atleast_1d(_field(inpstr, "ttrans"))[0] - 11.0
    da1 = _field(inpstr, "xdates") - ttrans0
    y1, y1_err = _get_y_yerr(_field(inpstr, "ind"), len(da1))
    hdates, hmag = _get_h_band(_field(inpstr, "oirinfo"), ttrans0)

    n = 40
    ax4.errorbar(da1[:n], y1[:n], yerr=y1_err[:n] if y1_err is not None else None, fmt="o", color=COLOR_XRAY, markersize=MSIZE, capsize=0, elinewidth=ELW)
    ax4.set_xlim(XR)
    ax4.set_xticks(XTICKS)
    ax4.set_ylim(1.45, 2.8)
    ax4.set_yticks([1.4, 1.8, 2.2, 2.6])
    ax4.set_ylabel(r"Γ", fontsize=YLABEL_FS)
    ax4.text(-8, 2.4, "GX 339-4 2007", fontsize=ANNOT_FS)
    ax4.axvline(0.0, linestyle="--", color="black", linewidth=VLINE_LW)

    ax4h = ax4.twinx()
    ax4h.set_ylim(14.4, 10.7)
    ax4h.set_ylabel("mag H", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
    if len(hdates) > 0:
        ax4h.plot(hdates, hmag, "o", color=COLOR_IR, markersize=MSIZE)

    radinfo = _field(inpstr, "radinfo")
    rdat = np.squeeze(radinfo["dates"]) - ttrans0
    freq = np.squeeze(radinfo["freq"])
    xx84 = np.where(freq == 8.64)[0]
    yy48 = np.where(freq == 4.8)[0]
    rflux = np.squeeze(radinfo["flux"])
    sub48 = _extract_radio_sub(rflux, yy48, len(rdat))
    sub84 = _extract_radio_sub(rflux, xx84, len(rdat))
    r48_y, r48_err = _get_y_yerr(sub48, len(yy48))
    r84_y, r84_err = _get_y_yerr(sub84, len(xx84))

    ax4r = _add_outward_right_axis(ax4, offset=1.0)
    ax4r.set_ylim(8.2, 28.0)
    ax4r.set_ylabel("R. Flux (mJy)", color=COLOR_RADIO, labelpad=RADIO_LABELPAD, fontsize=RIGHT_LABEL_FS)
    ax4r.errorbar(rdat[yy48], r48_y, yerr=r48_err, fmt="o", mfc="none", mec=COLOR_RADIO, ecolor=COLOR_RADIO, ms=MSIZE_RADIO, capsize=0, elinewidth=ELW, markeredgewidth=MEW)
    ax4r.errorbar(rdat[xx84], r84_y, yerr=r84_err, fmt="^", mfc="none", mec=COLOR_RADIO, ecolor=COLOR_RADIO, ms=MSIZE_RADIO, capsize=0, elinewidth=ELW, markeredgewidth=MEW)
    apply_axes_style(ax4, ax4h, ax4r, show_xlabel=False)

    # Panel 6 (üstten): GX 339-4, 2010/2011
    ax5 = _panel_axes(fig, x0, xe, y6_0, y6_1)
    s = _restore("/cdata1/senaozgur/hysteris_paper/outstrgx10r.sav")
    inpstr = s["outstrgx10r"]
    ttrans0 = np.atleast_1d(_field(inpstr, "ttrans"))[0] - 8.5
    da1 = _field(inpstr, "xdates") - ttrans0
    y1, y1_err = _get_y_yerr(_field(inpstr, "indp"), len(da1))
    hdates, hmag = _get_h_band(_field(inpstr, "oirinfo"), ttrans0)

    ax5.errorbar(da1, y1, yerr=y1_err, fmt="o", color=COLOR_XRAY, markersize=MSIZE, capsize=0, elinewidth=ELW)
    ax5.set_xlim(XR)
    ax5.set_xticks(XTICKS)
    ax5.set_ylim(1.35, 2.9)
    ax5.set_yticks([1.4, 1.8, 2.2, 2.6])
    ax5.set_ylabel(r"Γ", fontsize=YLABEL_FS)
    ax5.text(-8, 2.0, "GX 339-4 2011", fontsize=ANNOT_FS)
    ax5.axvline(0.0, linestyle="--", color="black", linewidth=VLINE_LW)

    ax5h = ax5.twinx()
    ax5h.set_ylim(14.4, 10.7)
    ax5h.set_ylabel("mag H", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
    if len(hdates) > 0:
        ax5h.plot(hdates, hmag, "o", color=COLOR_IR, markersize=MSIZE)

    radinfo = _field(inpstr, "radinfo")
    rdat = np.squeeze(radinfo["dates"]) - ttrans0
    freq = np.squeeze(radinfo["freq"])
    xx864 = np.where(freq == 8.64)[0]
    yy48 = np.where(freq == 4.8)[0]
    rflux = np.squeeze(radinfo["flux"])
    sub48 = _extract_radio_sub(rflux, yy48, len(rdat))
    sub84 = _extract_radio_sub(rflux, xx864, len(rdat))
    r48_y, r48_err = _get_y_yerr(sub48, len(yy48))
    r84_y, r84_err = _get_y_yerr(sub84, len(xx864))

    ax5r = _add_outward_right_axis(ax5, offset=1.0)
    ax5r.set_ylim(0.15, 29.95)
    ax5r.set_ylabel("")
    ax5r.errorbar(rdat[yy48], r48_y, yerr=r48_err, fmt="o", mfc="none", mec=COLOR_RADIO, ecolor=COLOR_RADIO, ms=MSIZE_RADIO, capsize=0, elinewidth=ELW, markeredgewidth=MEW)
    ax5r.errorbar(rdat[xx864], r84_y, yerr=r84_err, fmt="^", mfc="none", mec=COLOR_RADIO, ecolor=COLOR_RADIO, ms=MSIZE_RADIO, capsize=0, elinewidth=ELW, markeredgewidth=MEW)
    apply_axes_style(ax5, ax5h, ax5r, show_xlabel=False)

    # Panel 3 (üstten): GX 339-4, 2002/2003
    ax6 = _panel_axes(fig, x0, xe, y3_0, y3_1)
    s = _restore("/cdata1/senaozgur/hysteris_paper/outstrgx02r.sav")
    inpstr = s["outstrgx02r"]
    ttrans0 = np.atleast_1d(_field(inpstr, "ttrans", index=0))[0] - 12.0
    dates = _field(inpstr, "xdates", index=0) - ttrans0
    y1, y1_err = _get_y_yerr(_field(inpstr, "ind", index=0), len(dates))

    ax6.errorbar(dates, y1, yerr=y1_err, fmt="o", color=COLOR_XRAY, markersize=MSIZE, capsize=0, elinewidth=ELW)
    ax6.set_xlim(XR)
    ax6.set_xticks(XTICKS)
    ax6.set_ylim(1.5, 2.75)
    ax6.set_yticks([1.75, 2.0, 2.25, 2.5])
    ax6.set_ylabel(r"Γ", fontsize=YLABEL_FS)
    ax6.axvline(0.0, linestyle="--", color="black", linewidth=VLINE_LW)
    ax6.text(-8, 2.0, "GX 339-4, 2003", fontsize=ANNOT_FS)

    hdates, hmag = _get_h_band(_field(inpstr, "oirinfo"), ttrans0)
    ax6h = ax6.twinx()
    ax6h.set_ylim(14.2, 10.7)
    ax6h.set_yticks([14.2, 13.0, 11.9, 10.7])
    ax6h.set_ylabel("mag H", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
    if len(hdates) > 0:
        ax6h.plot(hdates, hmag, "o", color=COLOR_IR, markersize=MSIZE)

    radinfo = _field(inpstr, "radinfo")
    rdat = np.squeeze(radinfo["dates"]) - ttrans0
    freq = np.squeeze(radinfo["freq"])
    xx864 = np.where(freq == 8.64)[0]
    yy48 = np.where(freq == 4.8)[0]
    rflux = np.squeeze(radinfo["flux"])
    sub48 = _extract_radio_sub(rflux, yy48, len(rdat))
    sub84 = _extract_radio_sub(rflux, xx864, len(rdat))
    r48_y, r48_err = _get_y_yerr(sub48, len(yy48))
    r84_y, r84_err = _get_y_yerr(sub84, len(xx864))

    ax6r = _add_outward_right_axis(ax6, offset=1.0)
    ax6r.set_ylim(0.15, 59.95)
    ax6r.errorbar(rdat[yy48], r48_y, yerr=r48_err, fmt="o", mfc="none", mec=COLOR_RADIO, ecolor=COLOR_RADIO, ms=MSIZE_RADIO, capsize=0, elinewidth=ELW, markeredgewidth=MEW)
    ax6r.errorbar(rdat[xx864], r84_y, yerr=r84_err, fmt="^", mfc="none", mec=COLOR_RADIO, ecolor=COLOR_RADIO, ms=MSIZE_RADIO, capsize=0, elinewidth=ELW, markeredgewidth=MEW)
    apply_axes_style(ax6, ax6h, ax6r, show_xlabel=False)

    # Panel 7: MAXI J1820+070
    ax7 = _panel_axes(fig, x0, xe, y7_0, y7_1)

    dfs = []
    for state, fpath in MODEL_FILES.items():
        if os.path.exists(fpath):
            try:
                df = pd.read_csv(
                    fpath,
                    sep=r"\s+",
                    engine="python",
                    comment="#",
                    on_bad_lines="skip"
                )
                df["state"] = state
                dfs.append(df)
            except Exception as e:
                print(f"Warning: Skipping {fpath} due to read error: {e}")

    if dfs:
        df_all = pd.concat(dfs, ignore_index=True)
        param_name = "nthComp.Gamma"
        for state in df_all["state"].unique():
            d = df_all[df_all["state"] == state].copy()
            if param_name in d.columns and not d.empty:
                err_low_col = param_name + "_errlow"
                err_high_col = param_name + "_errhigh"
                
                yerr_low = abs(d[param_name] - d[err_low_col]) if err_low_col in d.columns else np.zeros(len(d))
                yerr_high = abs(d[err_high_col] - d[param_name]) if err_high_col in d.columns else np.zeros(len(d))
                
                ax7.errorbar(
                    d["MJD"] - MJD_TRANSITION, d[param_name], 
                    yerr=[yerr_low, yerr_high], fmt='o', color=COLOR_XRAY, 
                    markersize=MSIZE, capsize=0, linewidth=ELW, elinewidth=ELW
                )

    ax7.set_xlim(XR_MAXI)
    ax7.set_xticks(XTICKS_MAXI)
    ax7.set_ylim(1.4, 4.5)
    ax7.yaxis.set_major_locator(MultipleLocator(0.5))
    ax7.set_ylabel(r"Γ*", fontsize=YLABEL_FS)
    ax7.set_xlabel("Time (Days from NIR drop)", fontsize=XLABEL_FS)
    ax7.text(-9.3, 2.1, "MAXI J1820+070, 2018", fontsize=ANNOT_FS)
    ax7.axvline(0.0, linestyle="--", color="black", linewidth=VLINE_LW)

    x_sym7 = 2
    x_txt7 = 2.6
    y_coords7 = [4.20, 3.85, 3.50]

    ax7.plot(x_sym7, y_coords7[0], "o", color=COLOR_XRAY, markersize=LEG_MS)
    ax7.text(x_txt7, y_coords7[0], r"NICER Γ*", color=COLOR_XRAY, fontsize=LEG_FS, va="center")

    ax7.plot(x_sym7, y_coords7[1], "s", mfc="none", mec=COLOR_RADIO, markersize=LEG_MS, markeredgewidth=MEW)
    ax7.text(x_txt7, y_coords7[1], "AMI-LA, 15.5 GHz", color=COLOR_RADIO, fontsize=LEG_FS, va="center")

    ax7.plot(x_sym7, y_coords7[2], "o", color=COLOR_IR, markersize=LEG_MS)
    ax7.text(x_txt7, y_coords7[2], "REM K Band", color=COLOR_IR, fontsize=LEG_FS, va="center")

    if os.path.exists(MAG_FILE):
        df_mag = pd.read_csv(
            MAG_FILE,
            sep=r"\s+",
            engine="python",
            comment="#",
            on_bad_lines="skip"
        )
        df_mag["MJD"] = pd.to_numeric(df_mag["MJD"], errors="coerce")
        df_mag["mag"] = pd.to_numeric(df_mag["mag"], errors="coerce")
        df_mag["err"] = pd.to_numeric(df_mag["err"], errors="coerce")
        df_mag = df_mag.dropna()
        df_mag["t"] = df_mag["MJD"] - MJD_TRANSITION

        ax7h = ax7.twinx()
        ax7h.errorbar(df_mag["t"], df_mag["mag"], yerr=df_mag["err"], fmt='o', color=COLOR_IR, markersize=MSIZE, capsize=0, elinewidth=ELW)
        ax7h.set_ylim(12.6, 11)
        ax7h.set_ylabel("mag K", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
    else:
        ax7h = ax7.twinx()

    ax7r = _add_outward_right_axis(ax7, offset=1.0)
    if os.path.exists(RADIO_FILE):
        df_radio = pd.read_csv(RADIO_FILE)
        df_radio["t"] = df_radio["date (mjd)"] - MJD_TRANSITION
        df_radio["flux_mJy"] = df_radio["flux density (Jy)"] * 1000
        df_radio["flux_err_mJy"] = df_radio["flux density error (Jy)"] * 1000

        ax7r.scatter(df_radio["t"], df_radio["flux_mJy"], marker='s', color=COLOR_RADIO, facecolors='none', s=MSIZE_RADIO_P7, linewidths=MEW)
        
    ax7r.set_ylim(0.1, 35)
    apply_axes_style(ax7, ax7h, ax7r, show_xlabel=True)

    if SHOW_PANEL_LABELS:
        for ax, lab in zip([ax1, ax2, ax6, ax3, ax4, ax5, ax7], string.ascii_lowercase):
            ax.text(0.95, 0.85, lab, transform=ax.transAxes, fontsize=PANEL_FS,
                    va='top', ha='right', fontfamily='STIXGeneral')

    if bw:
        for ax in fig.axes:
            for line in ax.get_lines():
                line.set_color("black")

    if ps:
        fname = "plindmw_bw.eps" if bw else "plindmw.eps"
        fig.savefig(fname, format="eps")
        fig.savefig(os.path.splitext(fname)[0] + ".png", format="png", dpi=300)
        plt.close(fig)
        return fname
    else:
        fig.savefig("rise_v1.png", format="png", dpi=300, bbox_inches=SAVE_BBOX)
        plt.show()
        return fig

if __name__ == "__main__":
    plind_mw()
