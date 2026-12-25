import os
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
import numpy as np
import pandas as pd
import string
from scipy.io import readsav

# ─── Global Styling & Fonts ──────────────────────────────────────────────────
# ---------------- STYLE SETTINGS (rise.py ile aynı; buradan düzenle) ----------------
plt.rcParams['font.family']      = 'STIXGeneral'
plt.rcParams['mathtext.fontset'] = 'stix'

YLABEL_FS  = 22   # y-axis titles (sol + sağ eksenler)
XLABEL_FS  = 22   # x-axis title
YTICK_FS   = 20  # y tick numbers
XTICK_FS   = 20  # x tick numbers
PANEL_FS   = 32    # a, b, c ... harfleri
ANNOT_FS   = 22    # panel içi kaynak adı (örn. "GX 339-4 2005")
LEG_FS     = 15   # panel içi mini legend yazıları
LEG_MS     = 8     # mini legend sembol boyutu
LEG1_FS    = LEG_FS   # panel 1 legend: diger legend'larla ayni (rise ile ayni)
LEG1_MS    = LEG_MS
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
FIG_W   = 13   # rise_hysteris.py ile AYNI olmali
PANEL_H = 3.4
# İçeri bakan sağ radyo ekseni: tick yazıları ve eksen başlığı konumu (gerekirse ayarla)
RADIO_TICK_PAD = -36
RADIO_LABELPAD = -60
RIGHT_LABEL_FS = 18   # sağ eksenlerin başlık boyutu (mag H/K ve R. Flux)
RIGHT_TICK_FS  = 17   # sağ eksenlerin tick sayı boyutu (mag ve radyo)
RIGHT_MAG_MINOR   = 3   # sag mag ekseni minor tick bolme sayisi (rise ile ayni)
RIGHT_RADIO_MINOR = 2   # sag radyo ekseni minor tick bolme sayisi (rise ile ayni)
SHOW_PANEL_LABELS = False   # True yaparsan rise.py gibi a,b,c... harfleri eklenir
# ------------------------------------------------------------------------------------
COLOR_XRAY = "black"
COLOR_IR = "red"
COLOR_RADIO = "blue"
COLOR_SMARTS = "#B22222"
XR = (-23, 23)
XTICKS = np.arange(-20, 21, 5)
XR_P6 = (-23, 23)
XTICKS_P6 = np.arange(-20, 21, 5)
XR_P7 = (-23, 23)
XTICKS_P7 = np.arange(-20, 21, 5)

# ─── MAXI J1820+070 Paths & Constants ─────────────────────────────────────────
MAXI_MODEL_FILES = {
    "hard": (
        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hard_98.txt"
    ),
    "hims": (
        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hims_99.txt"
    ),
    "hims_decay": (
        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hims_decay_101.txt"
    ),
    "soft": (
        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_soft_95.txt"
    ),
    "hard_decay": (
        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hard_decay_104.txt"
    ),
    "hims_decay2": (
        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hims_decay_105.txt"
    ),
    "soft2": (
        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_soft_106.txt"
    ),
}
REM_H_FILE = "/cdata1/senaozgur/nicer/MAXIJ1820p070/optic_data/H_MAXIJ1820.txt"
SMARTS_H_FILE = (
    "/cdata1/senaozgur/nicer/MAXIJ1820p070/optic_data/smarts-h-band.txt"
)
RADIO_FILE = (
    "/cdata1/senaozgur/nicer/MAXIJ1820p070/radio_data/amila_radioflux.txt"
)
MJD_TRANSITION_1820 = 58397
STATE_COLORS = {
    "hard": "black",
    "hims": "#4A6A10",
    "soft": "black",
    "hims_decay": "black",
    "hard_decay": "black",
    "hims_decay2": "black",
    "soft2": "black",
}


# ─── Helper Functions ─────────────────────────────────────────────────────────
def load_sav(path, varname=None):
  sav = readsav(path, python_dict=True, verbose=False)
  if varname is not None:
    return sav[varname]
  candidates = [
      v for v in sav.values() if isinstance(v, np.ndarray) and v.dtype.names
  ]
  if not candidates:
    raise ValueError(f"No structure array found in {path}.")
  return candidates[0]


def get_field(row, field):
  for key in (field, field.upper(), field.lower()):
    try:
      return row[key]
    except (KeyError, TypeError, IndexError, ValueError):
      pass
  for key in (field, field.upper(), field.lower()):
    val = getattr(row, key, None)
    if val is not None:
      return val
  raise KeyError(f"Field '{field}' not found on row.")


def orient_and_trim(x_raw, arr2d, ttrans0=0.0):
  x_raw = np.asarray(x_raw)
  arr2d = np.asarray(arr2d)
  if arr2d.shape[0] == 2 and arr2d.shape[1] != 2:
    val, err = arr2d[0, :], arr2d[1, :]
  else:
    val, err = arr2d[:, 0], arr2d[:, 1]
  nz = np.nonzero(x_raw)[0]
  if len(nz) == 0:
    return x_raw[:0], val[:0], err[:0]
  n = nz[-1] + 1
  return x_raw[:n] - ttrans0, val[:n], err[:n]


def trim_1d(x_raw, y, ttrans0=0.0):
  x_raw = np.asarray(x_raw)
  nz = np.nonzero(x_raw)[0]
  if len(nz) == 0:
    return x_raw[:0], y[:0]
  n = nz[-1] + 1
  return x_raw[:n] - ttrans0, y[:n]


def get_nir_data(row, ttrans0, mag_field="MWMAG"):
  mwdates = np.asarray(get_field(row, "MWDATES"))
  mwmag = np.asarray(get_field(row, mag_field))
  if mwmag.ndim == 2:
    jx, jy, _ = orient_and_trim(mwdates, mwmag, ttrans0=ttrans0)
  else:
    jx, jy = trim_1d(mwdates, mwmag, ttrans0=ttrans0)
  return jx, jy


def _add_outward_right_axis(ax, offset=1.0):
  ax2 = ax.twinx()
  ax2.spines["right"].set_position(("axes", offset))
  ax2.set_frame_on(True)
  ax2.patch.set_visible(False)
  return ax2


def _panel_axes(fig, x0, xe, y0, y1):
  return fig.add_axes([x0, y0, xe - x0, y1 - y0])

from matplotlib.ticker import MaxNLocator
def apply_axes_style(ax, ax_mag, ax_radio=None, show_xlabel=False):
  """rise.py ile aynı görünüm: kalın spine, içe bakan tick'ler, büyük STIX yazılar."""
  for spine in ax.spines.values():
    spine.set_linewidth(SPINE_LW)
    spine.set_color("black")
  ax.tick_params(
      axis="x", which="major", direction="in", top=True, bottom=True,
      length=XTICK_LEN, width=TICK_W, labelsize=XTICK_FS, pad=8,
      color="black", labelcolor="black", labelbottom=show_xlabel,
  )
  ax.tick_params(
      axis="x", which="minor", direction="in", top=True, bottom=True,
      length=XTICK_LEN_MINOR, width=TICK_W_MINOR, color="black",
  )
  ax.tick_params(
      axis="y", which="major", direction="in", left=True, right=False,
      length=YTICK_LEN, width=TICK_W, labelsize=YTICK_FS, pad=8,
      color="black", labelcolor="black",
  )
  ax.tick_params(
      axis="y", which="minor", direction="in", left=True, right=False,
      length=YTICK_LEN_MINOR, width=TICK_W_MINOR, color="black",
  )
  ax.xaxis.set_minor_locator(AutoMinorLocator())
  ax.yaxis.set_minor_locator(AutoMinorLocator(5))

  # ─── NIR Magnitude Axis (Red Spine) ────────────────────────────────────────
  ax_mag.spines["right"].set_linewidth(SPINE_LW)
  ax_mag.spines["right"].set_color(COLOR_IR)
  ax_mag.spines["right"].set_position(("axes", 1.0))
  ax_mag.yaxis.set_ticks_position("right")
  ax_mag.yaxis.set_label_position("right")
  ax_mag.tick_params(
      axis="y", which="major", direction="out", length=YTICK_LEN,
      width=TICK_W, labelsize=RIGHT_TICK_FS, pad=8, colors=COLOR_IR,
  )
  ax_mag.tick_params(
      axis="y", which="minor", direction="out", length=YTICK_LEN_MINOR,
      width=TICK_W_MINOR, colors=COLOR_IR,
  )
  ax_mag.yaxis.set_minor_locator(AutoMinorLocator(RIGHT_MAG_MINOR))
  ax_mag.yaxis.set_major_locator(MaxNLocator(nbins=3))

  # ─── Radio Axis (Blue Spine) ──────────────────────────────────────────────
  if ax_radio:
    ax_radio.spines["right"].set_linewidth(SPINE_LW)
    ax_radio.spines["right"].set_color(COLOR_RADIO)
    ax_radio.spines["right"].set_position(("axes", 1.0))
    ax_radio.yaxis.set_ticks_position("right")
    ax_radio.yaxis.set_label_position("right")
    ax_radio.tick_params(
        axis="y", which="major", direction="in", pad=RADIO_TICK_PAD,
        length=YTICK_LEN, width=TICK_W, labelsize=RIGHT_TICK_FS,
        colors=COLOR_RADIO,
    )
    ax_radio.tick_params(
        axis="y", which="minor", direction="in",
        length=YTICK_LEN_MINOR, width=TICK_W_MINOR, colors=COLOR_RADIO,
    )
    ax_radio.yaxis.set_minor_locator(AutoMinorLocator(RIGHT_RADIO_MINOR))


# ─── Main Plotting Function ───────────────────────────────────────────────────
def plot_decay(sav_path, outfile="decay_v2.png"):
  data = load_sav(sav_path)
  x0, xe = 0.12, 0.84
  fig = plt.figure(figsize=(FIG_W, 7 * PANEL_H))
  y_bottom, y_top = 0.05, 0.99
  gap = 0.0  # Set gap to zero to remove space between panels

  h = (y_top - y_bottom) / 7.0

  p7_y0, p7_y1 = y_bottom, y_bottom + h
  p6_y0, p6_y1 = p7_y1, p7_y1 + h
  p5_y0, p5_y1 = p6_y1, p6_y1 + h
  p4_y0, p4_y1 = p5_y1, p5_y1 + h
  p3_y0, p3_y1 = p4_y1, p4_y1 + h
  p2_y0, p2_y1 = p3_y1, p3_y1 + h
  p1_y0, p1_y1 = p2_y1, p2_y1 + h

  # ─── Panel 1: 4U 1543-47 (idx 4) ──────────────────────────────────────────
  ax1 = _panel_axes(fig, x0, xe, p1_y0, p1_y1)
  row1 = data[4]
  ttrans0_raw = np.atleast_1d(get_field(row1, "TTRANS"))[0]
  mwtrans1 = np.atleast_1d(get_field(row1, "MWTRANS"))[0]
  ttrans0 = ttrans0_raw + mwtrans1
  xdates = np.asarray(get_field(row1, "XDATES"))
  ind = np.asarray(get_field(row1, "IND"))
  x, y, yerr = orient_and_trim(xdates, ind, ttrans0=ttrans0)
  ax1.errorbar(
      x,
      y,
      yerr=yerr,
      fmt="o",
      color=COLOR_XRAY,
      ms=MSIZE,
      elinewidth=ELW,
      capsize=0,
  )
  ax1.set_xlim(XR)
  ax1.set_xticks(XTICKS)
  ax1.set_ylim(1.55, 2.7)   # üst sınır legend'a yer açmak için 2.5 -> 2.7
  ax1.set_ylabel(r"Γ", fontsize=YLABEL_FS)
  ax1.axvline(0.0, ls="--", color="black", lw=VLINE_LW)
  ax1.text(-21.0, 1.8, "4U 1543-47", fontsize=ANNOT_FS, va="center")

  x_sym, x_txt = 13.2, 14.2   # panel 1 legend x konumu (sağa kaydırmak için artır)
  y_coords = [2.62, 2.50, 2.38, 2.26, 2.14]   # legend yukarı alındı (veriyle çakışmasın)
  ax1.plot(x_sym, y_coords[0], "o", color=COLOR_XRAY, markersize=LEG1_MS)
  ax1.text(
      x_txt, y_coords[0], r"RXTE Γ", color=COLOR_XRAY, fontsize=LEG1_FS, va="center"
  )
  ax1.plot(x_sym, y_coords[1], "o", color=COLOR_IR, markersize=LEG1_MS)
  ax1.text(
      x_txt, y_coords[1], "SMARTS NIR", color=COLOR_IR, fontsize=LEG1_FS, va="center"
  )
  ax1.plot(
      x_sym,
      y_coords[2],
      "o",
      mfc="none",
      mec=COLOR_RADIO,
      markersize=LEG1_MS,
      markeredgewidth=MEW,
  )
  ax1.text(
      x_txt,
      y_coords[2],
      "ATCA, 4.8 GHz",
      color=COLOR_RADIO,
      fontsize=LEG1_FS,
      va="center",
  )
  ax1.plot(
      x_sym,
      y_coords[3],
      "^",
      mfc="none",
      mec=COLOR_RADIO,
      markersize=LEG1_MS,
      markeredgewidth=MEW,
  )
  ax1.text(
      x_txt,
      y_coords[3],
      "ATCA, 8.4 GHz",
      color=COLOR_RADIO,
      fontsize=LEG1_FS,
      va="center",
  )
  ax1.plot(
      x_sym,
      y_coords[4],
      "D",
      mfc="none",
      mec=COLOR_RADIO,
      markersize=LEG1_MS,
      markeredgewidth=MEW,
  )
  ax1.text(
      x_txt,
      y_coords[4],
      "MOST, 0.84 GHz",
      color=COLOR_RADIO,
      fontsize=LEG1_FS,
      va="center",
  )

  jx, jy = get_nir_data(row1, ttrans0)
  ax1h = ax1.twinx()
  ax1h.plot(jx, jy, "o", color=COLOR_IR, ms=MSIZE)
  ax1h.set_ylim(14.8, 13.4)
  ax1h.set_ylabel("mag J", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)

  radio4 = dict(
      rdat=np.array([52487.0, 52490.0]),
      r48=[[0.0, 4.00], [0.0, 0.15]],
      r84=[[0.0, 4.19], [0.0, 0.16]],
      r084=[[5.2, 0.9], [1.0, 0.0]],
  )
  ax1r = _add_outward_right_axis(ax1, offset=1.0)
  ax1r.set_ylim(3.3, 6.4)
  rdat = radio4["rdat"] - ttrans0
  ax1r.errorbar(
      rdat,
      radio4["r48"][0],
      yerr=radio4["r48"][1],
      fmt="o",
      mfc="none",
      mec=COLOR_RADIO,
      ecolor=COLOR_RADIO,
      ms=MSIZE_RADIO,
      markeredgewidth=MEW,
      capsize=0,
      elinewidth=ELW,
  )
  ax1r.errorbar(
      rdat,
      radio4["r84"][0],
      yerr=radio4["r84"][1],
      fmt="^",
      mfc="none",
      mec=COLOR_RADIO,
      ecolor=COLOR_RADIO,
      ms=MSIZE_RADIO,
      markeredgewidth=MEW,
      capsize=0,
      elinewidth=ELW,
  )
  ax1r.errorbar(
      rdat,
      radio4["r084"][0],
      yerr=radio4["r084"][1],
      fmt="D",
      mfc="none",
      mec=COLOR_RADIO,
      ecolor=COLOR_RADIO,
      ms=MSIZE_RADIO,
      markeredgewidth=MEW,
      capsize=0,
      elinewidth=ELW,
  )
  apply_axes_style(ax1, ax1h, ax1r, show_xlabel=False)
    # In Panel 1, after apply_axes_style(ax1, ax1h, ax1r, ...):
  ax1r.set_yticks([4, 6])  # Specify exact tick locations
  ax1r.tick_params(axis="y", which="major", pad=RADIO_TICK_PAD)

  # ─── Panel 2: XTE J1550-564 (idx 5) ───────────────────────────────────────
  ax2 = _panel_axes(fig, x0, xe, p2_y0, p2_y1)
  row2 = data[5]
  ttrans0_raw = np.atleast_1d(get_field(row2, "TTRANS"))[0]
  mwtrans2 = np.atleast_1d(get_field(row2, "MWTRANS"))[0]
  ttrans0 = ttrans0_raw + mwtrans2
  x, y, yerr = orient_and_trim(
      get_field(row2, "XDATES"), get_field(row2, "IND"), ttrans0=ttrans0
  )
  ax2.errorbar(
      x,
      y,
      yerr=yerr,
      fmt="o",
      color=COLOR_XRAY,
      ms=MSIZE,
      elinewidth=ELW,
      capsize=0,
  )
  ax2.set_xlim(XR)
  ax2.set_xticks(XTICKS)
  ax2.set_ylim(1.45, 2.55)
  ax2.set_ylabel(r"Γ", fontsize=YLABEL_FS)
  ax2.axvline(0.0, ls="--", color="black", lw=VLINE_LW)
  ax2.text(7, 2.0, "XTE J1550-564", fontsize=ANNOT_FS)
  jx, jy = get_nir_data(row2, ttrans0)
  ax2h = ax2.twinx()
  ax2h.plot(jx, jy, "o", color=COLOR_IR, ms=MSIZE)
  ax2h.set_ylim(14.9, 13.8)
  ax2h.set_ylabel("mag J", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
  apply_axes_style(ax2, ax2h, show_xlabel=False)

  # ─── Panel 4 (üstten): GX 339-4 2005 (idx 1) ───────────────────────────────────────
  ax3 = _panel_axes(fig, x0, xe, p4_y0, p4_y1)
  row3 = data[1]
  ttrans0_raw = np.atleast_1d(get_field(row3, "TTRANS"))[0]
  mwtrans3 = np.atleast_1d(get_field(row3, "MWTRANS"))[0]
  ttrans0 = ttrans0_raw + mwtrans3
  x, y, yerr = orient_and_trim(
      get_field(row3, "XDATES"), get_field(row3, "IND"), ttrans0=ttrans0
  )
  ax3.errorbar(
      x,
      y,
      yerr=yerr,
      fmt="o",
      color=COLOR_XRAY,
      ms=MSIZE,
      elinewidth=ELW,
      capsize=0,
  )
  ax3.set_xlim(XR)
  ax3.set_xticks(XTICKS)
  ax3.set_ylim(1.45, 2.7)
  ax3.set_ylabel(r"Γ", fontsize=YLABEL_FS)
  ax3.axvline(0.0, ls="--", color="black", lw=VLINE_LW)
  ax3.text(-15.0, 1.9, "GX 339-4 2005", fontsize=ANNOT_FS)
  jx, jy = get_nir_data(row3, ttrans0)
  ax3h = ax3.twinx()
  ax3h.plot(jx, jy, "o", color=COLOR_IR, ms=MSIZE)
  ax3h.set_ylim(15.0, 12.6)
  ax3h.set_ylabel("mag J", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
  radio1 = dict(
      rdat=np.array(
          [53481.73, 53484.67, 53488.58, 53489.65, 53490.63, 53493.88]
      ),
      r48=[
          [4.35, 4.39, 3.07, 2.88, 2.53, 1.73],
          [0.05, 0.06, 0.10, 0.08, 0.05, 0.1],
      ],
      r84=[
          [4.73, 4.23, 3.46, 3.32, 2.94, 1.92],
          [0.05, 0.08, 0.13, 0.1, 0.07, 0.14],
      ],
  )
  ax3r = _add_outward_right_axis(ax3, offset=1.0)
  ax3r.set_ylim(1.55, 4.95)
  ax3r.set_ylabel("R. Flux (mJy)", color=COLOR_RADIO, labelpad=RADIO_LABELPAD, fontsize=RIGHT_LABEL_FS)
  rdat = radio1["rdat"] - ttrans0
  ax3r.errorbar(
      rdat,
      radio1["r48"][0],
      yerr=radio1["r48"][1],
      fmt="o",
      mfc="none",
      mec=COLOR_RADIO,
      ecolor=COLOR_RADIO,
      ms=MSIZE_RADIO,
      markeredgewidth=MEW,
      capsize=0,
      elinewidth=ELW,
  )
  ax3r.errorbar(
      rdat,
      radio1["r84"][0],
      yerr=radio1["r84"][1],
      fmt="^",
      mfc="none",
      mec=COLOR_RADIO,
      ecolor=COLOR_RADIO,
      ms=MSIZE_RADIO,
      markeredgewidth=MEW,
      capsize=0,
      elinewidth=ELW,
  )
  apply_axes_style(ax3, ax3h, ax3r, show_xlabel=False)

  # ─── Panel 5 (üstten): GX 339-4 2007 (idx 2) ───────────────────────────────────────
  ax4 = _panel_axes(fig, x0, xe, p5_y0, p5_y1)
  row4 = data[2]
  ttrans0_raw = np.atleast_1d(get_field(row4, "TTRANS"))[0]
  mwtrans4 = np.atleast_1d(get_field(row4, "MWTRANS"))[0]
  ttrans0 = ttrans0_raw + mwtrans4
  x, y, yerr = orient_and_trim(
      get_field(row4, "XDATES"), get_field(row4, "IND"), ttrans0=ttrans0
  )
  ax4.errorbar(
      x,
      y,
      yerr=yerr,
      fmt="o",
      color=COLOR_XRAY,
      ms=MSIZE,
      elinewidth=ELW,
      capsize=0,
  )
  ax4.set_xlim(XR)
  ax4.set_xticks(XTICKS)
  ax4.set_ylim(1.35, 2.8)
  ax4.set_ylabel(r"Γ", fontsize=YLABEL_FS)
  ax4.axvline(0.0, ls="--", color="black", lw=VLINE_LW)
  ax4.text(-16.0, 1.8, "GX 339-4 2007", fontsize=ANNOT_FS)
  jx, jy = get_nir_data(row4, ttrans0)
  ax4h = ax4.twinx()
  ax4h.plot(jx, jy, "o", color=COLOR_IR, ms=MSIZE)
  ax4h.set_ylim(15.4, 12.7)
  ax4h.set_ylabel("mag H", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
  radio2 = dict(
      rdat=np.array([54251.74, 54257.74, 54262.73, 54276.71]),
      r48=[[4.34, 2.63, 1.77, 1.69], [0.14, 0.15, 0.18, 0.06]],
      r84=[[4.37, 2.63, 2.01, 1.69], [0.09, 0.18, 0.15, 0.05]],
  )
  ax4r = _add_outward_right_axis(ax4, offset=1.0)
  ax4r.set_ylim(1.35, 4.95)
  ax4r.set_ylabel("R. Flux (mJy)", color=COLOR_RADIO, labelpad=RADIO_LABELPAD, fontsize=RIGHT_LABEL_FS)
  rdat = radio2["rdat"] - ttrans0
  ax4r.errorbar(
      rdat,
      radio2["r48"][0],
      yerr=radio2["r48"][1],
      fmt="o",
      mfc="none",
      mec=COLOR_RADIO,
      ecolor=COLOR_RADIO,
      ms=MSIZE_RADIO,
      markeredgewidth=MEW,
      capsize=0,
      elinewidth=ELW,
  )
  ax4r.errorbar(
      rdat,
      radio2["r84"][0],
      yerr=radio2["r84"][1],
      fmt="^",
      mfc="none",
      mec=COLOR_RADIO,
      ecolor=COLOR_RADIO,
      ms=MSIZE_RADIO,
      markeredgewidth=MEW,
      capsize=0,
      elinewidth=ELW,
  )
  apply_axes_style(ax4, ax4h, ax4r, show_xlabel=False)

  # ─── Panel 6 (üstten): GX 339-4 2011 (idx 3) ───────────────────────────────────────
  ax5 = _panel_axes(fig, x0, xe, p6_y0, p6_y1)
  row5 = data[3]
  ttrans0_raw = np.atleast_1d(get_field(row5, "TTRANS"))[0]
  mwtrans5 = np.atleast_1d(get_field(row5, "MWTRANS"))[0]
  ttrans0 = ttrans0_raw + mwtrans5
  x, y, yerr = orient_and_trim(
      get_field(row5, "XDATES"), get_field(row5, "IND"), ttrans0=ttrans0
  )
  ax5.errorbar(
      x,
      y,
      yerr=yerr,
      fmt="o",
      color=COLOR_XRAY,
      ms=MSIZE,
      elinewidth=ELW,
      capsize=0,
  )
  ax5.set_xlim(XR)
  ax5.set_xticks(XTICKS)
  ax5.set_ylim(1.35, 2.8)
  ax5.set_ylabel(r"Γ", fontsize=YLABEL_FS)
  ax5.axvline(0.0, ls="--", color="black", lw=VLINE_LW)
  ax5.text(-11.0, 2.5, "GX 339-4 2011", fontsize=ANNOT_FS)
  jx, jy = get_nir_data(row5, ttrans0)
  ax5h = ax5.twinx()
  ax5h.plot(jx, jy, "o", color=COLOR_IR, ms=MSIZE)
  ax5h.set_ylim(15.4, 12.7)
  ax5h.set_ylabel("mag H", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
  radio3 = dict(
      rdat=np.array([
          55598.86,
          55601.77,
          55605.81,
          55607.08,
          55610.08,
          55612.97,
          55616.69,
          55619.73,
          55623.66,
          55627.10,
          55629.66,
      ]),
      r48=[
          [0.36, 0.79, 4.45, 4.07, 3.85, 3.31, 2.54, 1.75, 1.32, 1.11, 1.13],
          [
              0.03,
              0.03,
              0.04,
              0.04,
              0.1,
              0.05,
              0.04,
              0.1,
              0.04,
              0.05,
              0.05,
          ],
      ],
      r84=[
          [0.39, 0.59, 4.17, 3.87, 3.98, 3.84, 2.95, 2.42, 1.64, 1.26, 1.38],
          [
              0.04,
              0.04,
              0.05,
              0.05,
              0.1,
              0.05,
              0.04,
              0.1,
              0.05,
              0.1,
              0.08,
          ],
      ],
  )
  ax5r = _add_outward_right_axis(ax5, offset=1.0)
  ax5r.set_ylim(0.15, 4.95)
  ax5r.set_ylabel("")
  rdat = radio3["rdat"] - ttrans0
  ax5r.errorbar(
      rdat,
      radio3["r48"][0],
      yerr=radio3["r48"][1],
      fmt="o",
      mfc="none",
      mec=COLOR_RADIO,
      ecolor=COLOR_RADIO,
      ms=MSIZE_RADIO,
      markeredgewidth=MEW,
      capsize=0,
      elinewidth=ELW,
  )
  ax5r.errorbar(
      rdat,
      radio3["r84"][0],
      yerr=radio3["r84"][1],
      fmt="^",
      mfc="none",
      mec=COLOR_RADIO,
      ecolor=COLOR_RADIO,
      ms=MSIZE_RADIO,
      markeredgewidth=MEW,
      capsize=0,
      elinewidth=ELW,
  )
  apply_axes_style(ax5, ax5h, ax5r, show_xlabel=False)

  # ─── Panel 3 (üstten): GX 339-4 2003 (idx 0) ───────────────────────────────────────
  ax6 = _panel_axes(fig, x0, xe, p3_y0, p3_y1)
  row6 = data[0]
  ttrans0_raw = np.atleast_1d(get_field(row6, "TTRANS"))[0]
  mwtrans6 = np.atleast_1d(get_field(row6, "MWTRANS"))[0]
  ttrans0 = ttrans0_raw + mwtrans6
  x, y, yerr = orient_and_trim(
      get_field(row6, "XDATES"), get_field(row6, "IND"), ttrans0=ttrans0
  )
  ax6.errorbar(
      x,
      y,
      yerr=yerr,
      fmt="o",
      color=COLOR_XRAY,
      ms=MSIZE,
      elinewidth=ELW,
      capsize=0,
  )
  ax6.set_xlim(XR_P6)
  ax6.set_xticks(XTICKS_P6)
  ax6.set_ylim(1.5, 2.55)
  ax6.set_ylabel(r"Γ", fontsize=YLABEL_FS)
  ax6.axvline(0.0, ls="--", color="black", lw=VLINE_LW)
  ax6.text(-10.0, 2.25, "GX 339-4, 2003", fontsize=ANNOT_FS)
  jx, jy = get_nir_data(row6, ttrans0)
  ax6h = ax6.twinx()
  ax6h.plot(jx, jy, "o", color=COLOR_IR, ms=MSIZE)
  ax6h.set_ylim(15.0, 13.0)
  ax6h.set_ylabel("mag H", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)
  apply_axes_style(ax6, ax6h, show_xlabel=False)

  # ─── Panel 7: MAXI J1820+070 Decay ─────────────────────────────────────────
  ax7 = _panel_axes(fig, x0, xe, p7_y0, p7_y1)
  dfs = []
  for state, fpath in MAXI_MODEL_FILES.items():
    state = state.strip()
    fpath = fpath.strip()
    if os.path.exists(fpath):
      try:
        df = pd.read_csv(
            fpath,
            sep=r"\s+",
            engine="python",
            comment="#",
            on_bad_lines="skip",
        )
        df["state"] = state
        dfs.append(df)
      except Exception as e:
        print(f"Warning: Skipping {fpath}: {e}")

  param_name = "nthComp.Gamma"
  err_low_col = param_name + "_errlow"
  err_high_col = param_name + "_errhigh"

  if dfs:
    df_all = pd.concat(dfs, ignore_index=True)
    for state in df_all["state"].unique():
      d = df_all[df_all["state"] == state].copy()
      if param_name not in d.columns or d.empty:
        continue
      color = STATE_COLORS.get(state, "black")
      if err_low_col in d.columns and err_high_col in d.columns:
        yerr_low = abs(d[param_name] - d[err_low_col])
        yerr_high = abs(d[err_high_col] - d[param_name])
        error_ratio = np.where(
            d[param_name] != 0,
            (yerr_low + yerr_high) / (2 * np.abs(d[param_name])),
            np.nan,
        )
        mask = ~np.isnan(error_ratio) & (error_ratio < 2.0)
        if mask.any():
          ax7.errorbar(
              d.loc[mask, "MJD"] - MJD_TRANSITION_1820,
              d.loc[mask, param_name],
              yerr=[yerr_low[mask].values, yerr_high[mask].values],
              fmt="o",
              color=color,
              capsize=0,
              ms=MSIZE,
              lw=ELW,
              elinewidth=ELW,
              alpha=1.0,
          )
      else:
        ax7.scatter(
            d["MJD"] - MJD_TRANSITION_1820,
            d[param_name],
            marker="o",
            color=color,
            s=20,
            alpha=1.0,
            edgecolors="black",
            linewidth=0.5,
        )

  ax7.set_xlim(XR_P7)
  ax7.set_xticks(XTICKS_P7)
  ax7.set_ylim(1.5, 4.8)
  ax7.yaxis.set_major_locator(MultipleLocator(0.5))
  ax7.set_ylabel(r"Γ*", fontsize=YLABEL_FS)
  ax7.set_xlabel("Time (Days from NIR rise)", fontsize=XLABEL_FS)
  ax7.text(-22.0, 1.6, "MAXI J1820+070, 2018", fontsize=ANNOT_FS)
  ax7.axvline(0.0, ls="--", color="black", lw=VLINE_LW)

  # ─── Panel 7 Legend (MAXI J1820+070) ──────────────────────────────────────
  x_sym, x_txt = -15.0, -14.0
  y_coords = [4.3, 4.0, 3.7, 3.4]

  ax7.plot(x_sym, y_coords[0], "o", color=COLOR_XRAY, markersize=LEG_MS)
  ax7.text(
      x_txt, y_coords[0], r"NICER Γ*", color=COLOR_XRAY, fontsize=LEG_FS, va="center"
  )

  ax7.plot(
      x_sym,
      y_coords[1],
      "s",
      mfc="none",
      mec=COLOR_RADIO,
      markersize=LEG_MS,
      markeredgewidth=MEW,
  )
  ax7.text(
      x_txt,
      y_coords[1],
      "AMI-LA, 15.5 GHz",
      color=COLOR_RADIO,
      fontsize=LEG_FS,
      va="center",
  )

  ax7.plot(x_sym, y_coords[2], "o", color=COLOR_IR, markersize=LEG_MS)
  ax7.text(
      x_txt, y_coords[2], "REM H Band", color=COLOR_IR, fontsize=LEG_FS, va="center"
  )

  ax7.plot(x_sym, y_coords[3], "o", color=COLOR_SMARTS, markersize=LEG_MS)
  ax7.text(
      x_txt,
      y_coords[3],
      "SMARTS H Band",
      color=COLOR_SMARTS,
      fontsize=LEG_FS,
      va="center",
  )

  ax7h = ax7.twinx()
  if os.path.exists(REM_H_FILE):
    df_mag = pd.read_csv(
        REM_H_FILE, sep=r"\s+", engine="python", comment="#", on_bad_lines="skip"
    )
    df_mag["MJD"] = pd.to_numeric(df_mag["MJD"], errors="coerce")
    df_mag["mag"] = pd.to_numeric(df_mag["mag"], errors="coerce")
    df_mag["err"] = pd.to_numeric(df_mag["err"], errors="coerce")
    df_mag = df_mag.dropna()
    df_mag["t"] = df_mag["MJD"] - MJD_TRANSITION_1820
    ax7h.errorbar(
        df_mag["t"],
        df_mag["mag"],
        yerr=df_mag["err"],
        fmt="o",
        color=COLOR_IR,
        ms=MSIZE,
        capsize=0,
        elinewidth=ELW,
    )

    if os.path.exists(SMARTS_H_FILE):
      df_h = pd.read_csv(SMARTS_H_FILE, sep=",")
      df_h.columns = df_h.columns.str.strip()
      df_h["MJD"] = pd.to_numeric(df_h["MJD"], errors="coerce")
      df_h["mag"] = pd.to_numeric(df_h["mag"], errors="coerce")
      df_h["err"] = pd.to_numeric(df_h["err"], errors="coerce")
      df_h = df_h.dropna()
      df_h["t"] = df_h["MJD"] - MJD_TRANSITION_1820
      ax7h.errorbar(
          df_h["t"],
          df_h["mag"],
          yerr=df_h["err"],
          fmt="o",
          color=COLOR_SMARTS,
          ms=MSIZE,
          capsize=0,
          elinewidth=ELW,
      )

  ax7h.set_ylim(13.85, 12.0)
  ax7h.set_ylabel("mag H", color=COLOR_IR, fontsize=RIGHT_LABEL_FS)

  ax7r = _add_outward_right_axis(ax7, offset=1.0)
  if os.path.exists(RADIO_FILE):
    df_radio = pd.read_csv(RADIO_FILE)
    df_radio["t"] = df_radio["date (mjd)"] - MJD_TRANSITION_1820
    df_radio["flux_mJy"] = df_radio["flux density (Jy)"] * 1000
    ax7r.scatter(
        df_radio["t"],
        df_radio["flux_mJy"],
        marker="s",
        color=COLOR_RADIO,
        facecolors="none",
        s=MSIZE_RADIO_P7,
        linewidths=MEW,
    )

  ax7r.set_ylim(1, 21)
  apply_axes_style(ax7, ax7h, ax7r, show_xlabel=True)

  if SHOW_PANEL_LABELS:
    for ax, lab in zip([ax1, ax2, ax6, ax3, ax4, ax5, ax7], string.ascii_lowercase):
      ax.text(0.95, 0.85, lab, transform=ax.transAxes, fontsize=PANEL_FS,
              va="top", ha="right", fontfamily="STIXGeneral")

  fig.savefig(outfile, format="png", dpi=300, bbox_inches=SAVE_BBOX)
  plt.show()
  return fig


if __name__ == "__main__":
  SAV_PATH = "/cdata1/senaozgur/hysteris_paper/goodirstrsnr_last.sav"
  plot_decay(SAV_PATH)
