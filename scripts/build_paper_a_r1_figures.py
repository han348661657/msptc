"""Build all 11 main publication figures (Figure_1.pdf .. Figure_11.pdf) and
1 supplementary figure (Figure_S1.pdf) for Paper A.

Reads exclusively from R2 computational products under results/paper_a_energies_r1/
and verified receiver/exergy benchmarks under results/paper_a_revision/, priced
with msptc.paper_a_cost_basis (reconstructed 2025-2026 350 MW-class cost basis).

Outputs:
  - docs/papers/paper-a-altitude-4E/revision-energies-20261125/current/Figure_1.pdf .. Figure_11.pdf, Figure_S1.pdf
  - results/paper_a_energies_r1/p4_figures/Figure_1.png .. Figure_11.png, Figure_S1.png (200 dpi)
  - results/paper_a_energies_r1/p4_figures/figure_manifest.json

Usage (from repository root):
  /Users/henry/miniconda3/bin/python3 -m scripts.build_paper_a_r1_figures
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from msptc.economics import crf
from msptc.io import load_config
from msptc.paper_a_cost_basis import RECONSTRUCTED_COST_BASIS, price_annual_dataframe

ROOT = Path(__file__).resolve().parents[1]
R1 = ROOT / 'results/paper_a_energies_r1'
P3_CORE = R1 / 'p3_core'
P3_PLANT = R1 / 'p3_plant'
P3_ENV = R1 / 'p3_env_econ'
P3_VAL = R1 / 'p3_validation_lit'
REV_OLD = ROOT / 'results/paper_a_revision'
PNG_DIR = R1 / 'p4_figures'
PDF_DIR = ROOT / 'docs/papers/paper-a-altitude-4E/revision-energies-20261125/current'

# MDPI Energies print width = 13.5 cm = 5.315 in (1:1 print scale -> >= 9.5 pt fonts)
PRINT_W_IN = 13.5 / 2.54  # 5.31496 in

# Colorblind-safe Okabe-Ito-inspired palette
C_SALT = '#0072B2'      # deep blue
C_SALT_L = '#56B4E9'    # sky blue
C_OIL = '#D55E00'       # vermilion / burnt orange
C_OIL_L = '#E69F00'     # amber
C_HITEC = '#009E73'     # bluish green
C_PURP = '#7B3294'      # purple
C_GRAY = '#555555'
C_LGRAY = '#BDBDBD'
C_DARK = '#1A1A1A'

AREA = 3462.0
GUARD_K = 12.0


def set_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.titlesize': 10.2,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.8,
        'xtick.labelsize': 9.2,
        'ytick.labelsize': 9.2,
        'legend.fontsize': 8.5,
        'axes.linewidth': 0.85,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'grid.alpha': 0.25,
        'grid.linewidth': 0.6,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
    })


def _price_r2_series(
    df: pd.DataFrame,
    metric: str,
    c_P_hx: float = 220.0,
    sm: float = 2.5,
) -> pd.Series:
    """Price physical rows using the 350 MW v2 component-built cost basis."""
    d_in = df.copy()
    if 'SM' not in d_in.columns:
        d_in['SM'] = float(sm)
    priced = price_annual_dataframe(d_in, c_P_hx=float(c_P_hx))
    col = 'LCOE_net_eval' if metric == 'net' else 'LCOE_export_eval'
    return priced[col]


def _save_fig(fig: plt.Figure, name: str, manifest_items: list[dict]):
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PDF_DIR / f'{name}.pdf'
    png_path = PNG_DIR / f'{name}.png'
    fig.savefig(pdf_path, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(png_path, dpi=200, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    sha_pdf = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    sha_png = hashlib.sha256(png_path.read_bytes()).hexdigest()
    manifest_items.append({
        'figure': name,
        'pdf_path': str(pdf_path.relative_to(ROOT)),
        'png_path': str(png_path.relative_to(ROOT)),
        'pdf_sha256': sha_pdf,
        'png_sha256': sha_png,
    })
    print(f'Saved {name}.pdf & {name}.png', flush=True)


# ---------------------------------------------------------------------------
# Figure 1: System Boundary & Hourly Electricity Ledger Schematic
# ---------------------------------------------------------------------------
def build_figure_1() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(PRINT_W_IN, 6.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    def draw_box(x, y, w, h, text, fc='#FFFFFF', ec=C_DARK, lw=1.1, fontsize=7.4, bold=False):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle='round,pad=0.25,rounding_size=1.5',
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha='center', va='center', fontsize=fontsize,
            fontweight='bold' if bold else 'normal',
            color=C_DARK, linespacing=1.16, zorder=4,
        )

    def arrow(x1, y1, x2, y2, color=C_DARK, lw=1.25, rad=0.0, ls='-'):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle='-|>,head_length=4.0,head_width=2.5',
            color=color, linewidth=lw, linestyle=ls,
            connectionstyle=f'arc3,rad={rad}', zorder=2,
        )
        ax.add_patch(arr)

    def orth_arrow(pts, color=C_DARK, lw=1.25, ls='-'):
        """Draw a multi-vertex orthogonal polyline with a single arrowhead at the final vertex."""
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        if len(pts) > 2:
            ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=2, solid_capstyle='butt')
        arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls=ls)

    pill = dict(boxstyle='round,pad=0.10', fc='white', ec='none', alpha=0.92)

    # ---------------- Panel (a) Direct Molten-Salt ----------------
    ax.text(0.5, 98.8, '(a) Direct molten-salt plant (Solar Salt, 290 → 540 °C)',
            fontsize=9.3, fontweight='bold', color=C_SALT, va='top')

    draw_box(1.0, 73.5, 29.0, 19.5,
             'Solar field + header\n600 m loop (5.77 m)\n+ 60 m hdr (3.0 m³)\nsalt 290 → 540 °C',
             fc='#F4F9FD', ec=C_SALT, fontsize=7.4)
    draw_box(39.0, 84.2, 21.5, 8.8, 'Hot tank 540 °C\n(direct TES)', fc='#FDEDEC', ec='#B03A2E', fontsize=7.4)
    draw_box(39.0, 70.5, 21.5, 9.2, 'Cold tank 290 °C\n(recirc. / drain recv.)', fc='#EBF5FB', ec=C_SALT, fontsize=7.2)
    draw_box(69.5, 73.5, 29.5, 19.5,
             'Power block\n0.74 × Carnot, 10% aux.\n$T_{\\mathrm{cond}}$ = 45 °C\n0.378 gross / 0.340 net MW$_e$',
             fc='#FFFFFF', ec=C_DARK, fontsize=7.0)

    draw_box(1.0, 52.8, 44.5, 13.8,
             'Receiver + header maint. ($T \\geq T_{\\min} + 12$ K)\n'
             '5 policies: (1) steady, (2) night setback,\n'
             '(3) TES disch., (4) cold-tank recirc., (5) drain–refill',
             fc='#F8F3FA', ec=C_PURP, fontsize=6.7)
    draw_box(52.0, 53.5, 34.8, 12.4,
             'Hourly electricity ledger\n'
             '$E_{\\exp} = \\max(E_{\\mathrm{gen}} - E_{\\mathrm{heat}}, 0)$\n'
             '$E_{\\mathrm{imp}} = \\max(E_{\\mathrm{heat}} - E_{\\mathrm{gen}}, 0)$',
             fc='#F9F9F9', ec=C_PURP, fontsize=7.0)

    # Arrows (a)
    arrow(30.3, 88.8, 38.7, 88.8, color='#B03A2E')
    ax.text(34.5, 90.8, 'charge', fontsize=6.9, color='#B03A2E', ha='center', bbox=pill)
    arrow(60.8, 88.6, 69.2, 87.2, color='#B03A2E')
    ax.text(65.0, 90.0, 'disch.', fontsize=6.9, color='#B03A2E', ha='center', bbox=pill)
    arrow(30.3, 81.8, 69.2, 81.8, color='#B03A2E', ls='-')
    ax.text(49.8, 82.2, 'direct supply 540 °C', fontsize=6.7, color='#B03A2E', ha='center', va='bottom', bbox=pill)
    arrow(69.2, 76.2, 60.8, 74.8, color=C_SALT)
    ax.text(65.0, 72.5, '290 °C', fontsize=6.8, color=C_SALT, ha='center', bbox=pill)
    arrow(38.7, 74.8, 30.3, 76.2, color=C_SALT)
    ax.text(34.5, 72.5, 'cold hdr', fontsize=6.8, color=C_SALT, ha='center', bbox=pill)

    # Single-arrow orthogonal polyline for E_gen
    orth_arrow([(89.5, 73.2), (89.5, 59.7), (87.1, 59.7)], color=C_PURP)
    ax.text(90.8, 66.8, '$E_{\\mathrm{gen}}$', fontsize=7.5, color=C_PURP, fontweight='bold', ha='left')
    arrow(51.7, 59.7, 45.8, 59.7, color=C_PURP)
    ax.text(48.7, 61.8, '$E_{\\mathrm{imp}}$', fontsize=7.3, color=C_PURP, ha='center', fontweight='bold', bbox=pill)
    arrow(14.5, 66.9, 14.5, 73.2, color=C_PURP)
    ax.text(15.6, 70.0, 'heat', fontsize=7.0, color=C_PURP, va='center')

    # Cold tank TES discharge / recirc & drain-refill bidirectional link
    arrow(43.5, 70.2, 37.5, 66.9, color=C_SALT, ls='--', lw=1.05)
    arrow(25.0, 73.2, 38.7, 71.2, color='#1E8449', ls='--', lw=1.05)
    ax.text(32.0, 68.2, 'TES / drain–refill', fontsize=6.3, color='#1E8449', ha='center', bbox=pill)

    # Divider line
    ax.plot([0.5, 99.5], [49.8, 49.8], color=C_LGRAY, lw=0.9, ls='-')

    # ---------------- Panel (b) Indirect Oil + Salt TES ----------------
    ax.text(0.5, 48.0, '(b) Thermal-oil field + indirect salt TES (VP-1, 290 → 390 °C)',
            fontsize=9.3, fontweight='bold', color=C_OIL, va='top')

    draw_box(1.0, 22.8, 25.0, 19.5,
             'Solar field + header\n600 m loop (5.77 m)\n+ 60 m hdr (3.0 m³)\noil 290 → 390 °C',
             fc='#FEF5EE', ec=C_OIL, fontsize=7.3)
    draw_box(31.2, 32.0, 18.8, 10.3,
             'Oil–salt HX\n15 K approach\n$c_P$=220 CNY/kW$_{\\mathrm{th}}$',
             fc='#FFF8EC', ec=C_OIL_L, fontsize=6.9)
    draw_box(59.8, 34.8, 14.5, 7.6, 'Hot salt\n375 °C', fc='#FDEDEC', ec='#B03A2E', fontsize=7.2)
    draw_box(59.8, 23.0, 14.5, 7.6, 'Cold salt\n305 °C', fc='#EBF5FB', ec=C_SALT, fontsize=7.2)
    draw_box(78.6, 22.8, 20.4, 19.5,
             'Power block\n0.74 × Carnot, 10% aux.\n$T_{\\mathrm{cond}}$ = 45 °C\n0.332 MW$_{\\mathrm{gross}}$ /\n0.298 MW$_e$ net',
             fc='#FFFFFF', ec=C_DARK, fontsize=6.5)

    draw_box(1.0, 2.0, 44.5, 12.6,
             'Receiver + header maint. ($T \\geq T_{\\min} + 12$ K)\n'
             'VP-1 $T_{\\min}$ = 12 °C ($T_g$ = 24 °C);\n'
             'electric steady / thermal-inertia check',
             fc='#F8F3FA', ec=C_PURP, fontsize=6.9)
    draw_box(52.0, 2.2, 34.8, 12.2,
             'Hourly electricity ledger\n'
             '$E_{\\exp} = \\max(E_{\\mathrm{gen}} - E_{\\mathrm{heat}}, 0)$\n'
             '$E_{\\mathrm{imp}} = \\max(E_{\\mathrm{heat}} - E_{\\mathrm{gen}}, 0)$',
             fc='#F9F9F9', ec=C_PURP, fontsize=7.0)

    # Oil charge path -> HX -> 320 C return recycled to header (strictly left of x=46)
    arrow(26.3, 38.2, 30.9, 38.2, color=C_OIL)
    ax.text(28.6, 40.3, '390 °C', fontsize=6.4, color=C_OIL, ha='center', bbox=pill)
    orth_arrow([(37.2, 31.7), (37.2, 26.8), (26.3, 26.8)], color='#1E8449', lw=1.35)
    ax.text(36.2, 27.6, '320 °C charge return\nrecycled to header', fontsize=6.1,
            color='#1E8449', fontweight='bold', ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.14', fc='#EAFAF1', ec='#1E8449', lw=0.7), zorder=5)

    # Salt charge (305 -> HX -> 375) and reverse discharge (375 -> HX -> 305 & 360 to PB) (x >= 50)
    arrow(50.3, 39.3, 59.5, 39.3, color='#B03A2E', lw=1.2)
    ax.text(54.9, 41.2, 'chg 375', fontsize=6.2, color='#B03A2E', ha='center', bbox=pill)
    arrow(59.5, 36.2, 50.3, 36.2, color='#922B21', ls='--', lw=1.1)
    ax.text(54.9, 33.9, 'disch.', fontsize=6.2, color='#922B21', ha='center', bbox=pill)

    # Cold salt <-> HX routed strictly in x=47..59.5
    orth_arrow([(59.5, 28.0), (53.2, 28.0), (53.2, 32.0), (50.3, 33.4)], color=C_SALT, lw=1.15)
    orth_arrow([(47.8, 31.7), (47.8, 24.8), (59.5, 24.8)], color=C_SALT, ls='--', lw=1.05)
    ax.text(54.8, 22.4, 'salt 305 °C', fontsize=6.2, color=C_SALT, ha='center', bbox=pill)

    # HX -> PB 360 C discharge steam/oil path (routed cleanly at y=44.3 above tanks)
    orth_arrow([(40.6, 42.6), (40.6, 44.4), (82.2, 44.4), (82.2, 42.6)], color='#922B21', ls='--', lw=1.15)
    ax.text(63.0, 44.5, 'disch. to PB (360 °C)', fontsize=6.4, color='#922B21', ha='center', va='center', bbox=pill)

    # Direct oil supply 390 C -> PB and 290 C oil return
    orth_arrow([(21.5, 22.5), (21.5, 19.6), (81.0, 19.6), (81.0, 22.5)], color=C_OIL, lw=1.25)
    ax.text(51.5, 19.6, 'direct supply 390 °C', fontsize=6.5, color=C_OIL, ha='center', va='center', bbox=pill)
    orth_arrow([(84.5, 22.5), (84.5, 16.5), (17.5, 16.5), (17.5, 22.5)], color=C_OIL_L, lw=1.15, ls=':')
    ax.text(51.5, 16.5, '290 °C oil return', fontsize=6.3, color='#9C5700', ha='center', va='center', bbox=pill)

    # Single-arrow orthogonal polyline for E_gen in (b)
    orth_arrow([(90.0, 22.5), (90.0, 8.3), (87.1, 8.3)], color=C_PURP)
    ax.text(91.2, 15.8, '$E_{\\mathrm{gen}}$', fontsize=7.5, color=C_PURP, fontweight='bold', ha='left')
    arrow(51.7, 8.3, 45.8, 8.3, color=C_PURP)
    ax.text(48.7, 10.2, '$E_{\\mathrm{imp}}$', fontsize=7.3, color=C_PURP, ha='center', fontweight='bold', bbox=pill)
    arrow(12.0, 14.9, 12.0, 22.5, color=C_PURP)
    ax.text(12.8, 18.6, 'heat', fontsize=7.0, color=C_PURP, va='center')

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig


# ---------------------------------------------------------------------------
# Figure 2: Dual-Route Hourly Simulation & Parity Workflow (Candidate A finalized)
# ---------------------------------------------------------------------------
def build_figure_2() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(PRINT_W_IN, 4.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Header bar
    ax.text(2.0, 96.5, 'Hourly simulation of the salt and oil plants',
            fontsize=11.0, fontweight='bold', color='#12263A', va='top')
    ax.text(2.0, 90.2, 'Golmud hourly weather  ·  Matched collector geometry  ·  One-loop thermal model',
            fontsize=7.7, color='#4E5D6C', va='top')
    ax.plot([2.0, 98.0], [85.2, 85.2], color='#CBD5E1', lw=0.9)

    def accent_card(x, y, w, h, title, body, fc, bar_col, title_col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0',
                                    facecolor=fc, edgecolor='none', zorder=2))
        ax.add_patch(Rectangle((x, y), 0.9, h, facecolor=bar_col, edgecolor='none', zorder=3))
        ax.text(x + 2.4, y + h - 3.2, title, fontsize=8.4, fontweight='bold',
                color=title_col, va='top', ha='left', zorder=4)
        ax.text(x + 2.4, y + h - 8.4, body, fontsize=6.9, color='#1F2937',
                va='top', ha='left', linespacing=1.32, zorder=4)

    # Top row cards
    accent_card(
        2.0, 62.0, 45.2, 19.5,
        'Direct molten salt',
        'Field outlet at 540 °C and cold header at 290 °C.\n'
        'Solar Salt feeds the power block or two-tank store.',
        '#EAF4F6', '#006E7F', '#005663',
    )
    accent_card(
        52.8, 62.0, 45.2, 19.5,
        'Thermal oil with indirect storage',
        'VP-1 outlet at 390 °C and cold header at 290 °C.\n'
        'An oil–salt exchanger couples field and store.',
        '#FBF1EA', '#A84300', '#9A3D00',
    )

    # Vertical arrows to middle cards
    arrow_kw = dict(arrowstyle='-|>,head_length=4.0,head_width=2.4', lw=1.2)
    ax.add_patch(FancyArrowPatch((24.6, 61.5), (24.6, 55.3), color='#006E7F', **arrow_kw))
    ax.add_patch(FancyArrowPatch((75.4, 61.5), (75.4, 55.3), color='#A84300', **arrow_kw))

    # Mid row cards
    accent_card(
        2.0, 35.0, 45.2, 19.8,
        'Salt-side operation',
        'Five freeze-protection policies: steady, setback,\n'
        'TES discharge, recirc., and nightly drain–refill.',
        '#EAF4F6', '#006E7F', '#005663',
    )
    accent_card(
        52.8, 35.0, 45.2, 19.8,
        'Oil-side operation',
        'Electric steady or thermal-inertia maintenance.\n'
        'Charge-return enthalpy is recovered in header.',
        '#FBF1EA', '#A84300', '#9A3D00',
    )

    # Merging bracket into Hourly energy balance
    ax.plot([24.6, 24.6, 75.4, 75.4], [34.6, 30.8, 30.8, 34.6], color='#475569', lw=1.15)
    ax.add_patch(FancyArrowPatch((50.0, 30.8), (50.0, 26.8), color='#475569', **arrow_kw))

    # Full-width balance strip
    ax.add_patch(FancyBboxPatch((2.0, 15.6), 96.0, 10.8, boxstyle='square,pad=0',
                                facecolor='#EFF3F6', edgecolor='none', zorder=2))
    ax.text(50.0, 23.8, 'Hourly energy balance', fontsize=8.8, fontweight='bold',
            color='#12263A', ha='center', va='top', zorder=4)
    ax.text(50.0, 19.2, 'Dispatch field and stored heat; track generation, heating, imports, and exports.',
            fontsize=7.2, color='#334155', ha='center', va='top', zorder=4)

    # Arrow down to parity outcome
    ax.add_patch(FancyArrowPatch((50.0, 15.2), (50.0, 11.2), color='#475569', **arrow_kw))

    ax.text(50.0, 9.8, 'Re-select storage duration and find the oil–salt cost crossing',
            fontsize=9.2, fontweight='bold', color='#12263A', ha='center', va='top')
    ax.text(50.0, 5.6, 'Evaluate net-energy and export-based LCOEs across the minimum operating temperature scan (90–240 °C)',
            fontsize=6.9, color='#334155', ha='center', va='top')
    ax.text(50.0, 1.9, 'Sensitivity to weather, equipment cost, and operating policy  ·  350 MW gross-power reference',
            fontsize=6.9, style='italic', color='#4E5D6C', ha='center', va='top')

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Model Verification (PTR70, Axial, PySAM + Operating Plants)
# ---------------------------------------------------------------------------
def build_figure_3() -> plt.Figure:
    bench = pd.read_csv(REV_OLD / 'receiver-benchmark.csv')
    conv = pd.read_csv(REV_OLD / 'quadrature-convergence.csv')
    pysam = pd.read_csv(P3_VAL / 'pysam_comparison_table.csv')

    fig = plt.figure(figsize=(PRINT_W_IN, 6.85))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.48], hspace=0.40, wspace=0.40)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # (a) PTR70 calibration consistency
    ax_a.plot(bench['absorber_C'], bench['measured_W_m'], 'o', color=C_DARK, ms=4.5,
              label='PTR70 meas. (n=11)')
    ax_a.plot(bench['absorber_C'], bench['model_W_m'], '-', color=C_SALT, lw=1.7,
              label='Receiver model')
    ax_a.text(0.05, 0.56, 'MAD = 3.29 W/m\nMax = 12.38 W/m', transform=ax_a.transAxes,
              ha='left', va='center', fontsize=7.4,
              bbox=dict(boxstyle='round,pad=0.22', fc='#F4F6F7', ec=C_LGRAY, lw=0.7))
    ax_a.set(xlabel='Absorber temp. (°C)', ylabel='Heat loss (W/m)',
             title='(a) PTR70 heat-loss check')
    ax_a.grid(True)
    ax_a.legend(loc='upper left', fontsize=7.2, frameon=True, framealpha=0.92)

    # (b) Axial segment convergence
    for fluid, lbl, col in [('solar_salt', 'Salt (900 W/m²)', C_SALT),
                            ('therminol_vp1', 'Oil (900 W/m²)', C_OIL)]:
        r = conv[(conv['DNI'] == 900) & (conv['fluid'] == fluid)].sort_values('segments')
        ref = float(r[r['segments'] == 16]['Q_W'].iloc[0])
        ax_b.plot(r['segments'], 100.0 * (r['Q_W'] / ref - 1.0), 'o-', color=col, lw=1.6, ms=4.2, label=lbl)
    r_300 = conv[(conv['DNI'] == 300) & (conv['fluid'] == 'solar_salt')].sort_values('segments')
    ref_300 = float(r_300[r_300['segments'] == 16]['Q_W'].iloc[0])
    ax_b.plot(r_300['segments'], 100.0 * (r_300['Q_W'] / ref_300 - 1.0), 's--', color=C_SALT_L,
              lw=1.3, ms=3.6, label='Salt (300 W/m²)')
    ax_b.axhline(0.0, color=C_GRAY, lw=0.8, ls=':')
    ax_b.set_xticks([1, 2, 4, 8, 16])
    ax_b.set(xlabel='Axial segments', ylabel='Diff. vs 16 seg. (%)',
             title='(b) Axial march convergence')
    ax_b.grid(True)
    ax_b.legend(loc='lower right', fontsize=7.1, frameon=True, framealpha=0.92)

    # (c) Independent PySAM & Operating Cold-Site CSP Plant Validation
    def get_row(case):
        return pysam[pysam['case'] == case].iloc[0]

    def fp_1d(case):
        return float(get_row(case)['field_fp_kWh_m2']) + 1e-6  # 43.25->43.3, 68.25->68.3

    items = [
        ('msptc Salt 6 h\n(steady)', float(get_row('msptc_salt_6h_d1_steady')['net_kWhe_m2']),
         f"FP {fp_1d('msptc_salt_6h_d1_steady'):.1f}", 'msptc_salt', None),
        ('msptc Salt 6 h\n(night setback)', float(get_row('msptc_salt_6h_d1_inertia')['net_kWhe_m2']),
         f"FP {fp_1d('msptc_salt_6h_d1_inertia'):.1f}", 'msptc_salt', None),
        ('PySAM Salt 6 h\n(isolated)', float(get_row('pysam_salt_6h_isolated')['net_kWhe_m2']),
         f"FP {fp_1d('pysam_salt_6h_isolated'):.1f} (−0.2%)", 'pysam_salt', None),
        ('PySAM Salt 6 h\n(commercial)', float(get_row('pysam_salt_6h_plant')['net_kWhe_m2']),
         f"FP {fp_1d('pysam_salt_6h_plant'):.1f}", 'pysam_salt', None),
        ('msptc VP-1 3 h\n(steady)', float(get_row('msptc_oil_3h_d1_steady')['net_kWhe_m2']),
         f"FP {fp_1d('msptc_oil_3h_d1_steady'):.1f}", 'msptc_oil', None),
        ('PySAM VP-1 3 h\n(isolated)', float(get_row('pysam_oil_3h_isolated')['net_kWhe_m2']),
         'FP 0.0 (no trace)', 'pysam_oil', None),
        ('CSIC Urat 100 MW\nOil (2022–25)', 261.7, '2025; 241.7–283.5', 'plant', (241.7, 283.5)),
        ('CGN Delingha\n50 MW Oil (2025)', 236.1, 'net (238.1 gross)', 'plant', None),
        ('Luneng Golmud\n50 MW Tower (2025)', 243.0, 'co-located', 'plant', None),
        ('Supcon Delingha\n50 MW Tower', 269.6, '258.3–280.8 (4-yr)', 'plant', (258.3, 280.8)),
    ]
    y_pos = np.arange(len(items))[::-1]
    color_map = {
        'msptc_salt': C_SALT,
        'pysam_salt': C_SALT_L,
        'msptc_oil': C_OIL,
        'pysam_oil': C_OIL_L,
        'plant': C_HITEC,
    }
    for y, (lbl, val, note, kind, rng) in zip(y_pos, items):
        col = color_map[kind]
        hatch = '//' if kind.startswith('pysam') else None
        ax_c.barh(y, val, height=0.64, color=col, edgecolor=C_DARK, linewidth=0.6,
                  hatch=hatch, alpha=0.88 if kind != 'plant' else 0.78)
        if rng is not None:
            ax_c.plot([rng[0], rng[1]], [y, y], color=C_DARK, lw=2.0, zorder=4)
            ax_c.plot([rng[0], rng[1]], [y, y], '|', color=C_DARK, ms=7, mew=1.6, zorder=4)
        txt_x = (rng[1] if rng is not None else val) + 4.0
        ax_c.text(txt_x, y, f'{val:.1f} [{note}]', va='center', fontsize=7.5, color=C_DARK)

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([it[0] for it in items], fontsize=7.6)
    ax_c.set_xlim(0, 470)
    ax_c.set(xlabel='Annual specific net electricity yield (kWh$_e$ m$^{-2}$ a$^{-1}$)',
             title='(c) PySAM & operating cold-site CSP plant check')
    ax_c.grid(True, axis='x')
    legend_handles = [
        Patch(fc=C_SALT, ec=C_DARK, label='msptc Salt'),
        Patch(fc=C_SALT_L, ec=C_DARK, hatch='//', label='PySAM Salt'),
        Patch(fc=C_OIL, ec=C_DARK, label='msptc Oil'),
        Patch(fc=C_OIL_L, ec=C_DARK, hatch='//', label='PySAM Oil'),
        Patch(fc=C_HITEC, ec=C_DARK, label='Operating CSP'),
    ]
    ax_c.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.45, -0.19),
                ncol=3, fontsize=7.4, frameon=True, framealpha=0.95)

    fig.subplots_adjust(left=0.22, right=0.98, top=0.94, bottom=0.14)
    return fig


# ---------------------------------------------------------------------------
# Figure 4: Design-Point Solar Exergy Account
# ---------------------------------------------------------------------------
def build_figure_4() -> plt.Figure:
    de = pd.read_csv(REV_OLD / 'design-exergy.csv')
    d = de[de['elevation'] == 2801].copy()

    fig, axes = plt.subplots(1, 2, figsize=(PRINT_W_IN, 3.25), sharey=True)
    titles = {'solar_salt': '(a) Solar Salt (540 °C)', 'therminol_vp1': '(b) Therminol VP-1 (390 °C)'}
    cols = ['field_loss_unutilized_W', 'storage_loss_W', 'pb_loss_unutilized_W', 'electric_W']
    bar_labels = ['Field\nloss', 'TES\n(off)', 'PB\nloss', 'Net\nelec.']
    bar_colors = ['#C4645C', '#DCAD75', '#688FBB', C_HITEC]

    for ax, fluid in zip(axes, ['solar_salt', 'therminol_vp1']):
        r = d[d['fluid'] == fluid].iloc[0]
        vals = [100.0 * float(r[c]) / float(r['solar_W']) for c in cols]
        bars = ax.bar(np.arange(4), vals, width=0.62, color=bar_colors, edgecolor=C_DARK, lw=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f'{v:.1f}%',
                    ha='center', va='bottom', fontsize=9.5,
                    fontweight='bold' if b is bars[-1] else 'normal', color=C_DARK)
        ax.set_xticks(range(4))
        ax.set_xticklabels(bar_labels, fontsize=8.4)
        ax.set_ylim(0, 74)
        ax.set_title(titles[fluid], fontsize=10.0)
        ax.grid(True, axis='y')

    axes[0].set_ylabel('Share of solar exergy (%)', fontsize=9.8)
    fig.tight_layout(pad=0.6)
    return fig


# ---------------------------------------------------------------------------
# Figure 5: Monthly Freeze-Protection Electricity (Steady Maintenance)
# ---------------------------------------------------------------------------
def build_figure_5() -> plt.Figure:
    md1 = pd.read_csv(P3_CORE / 'monthly_heating_d1.csv')
    s_old = pd.read_csv(REV_OLD / 'all-summary.csv')
    r_s = s_old[(s_old.fluid == 'solar_salt') & (s_old.weather == 'tmy') &
                (s_old.strategy == 'steady') & (s_old.minimum == 238) &
                (s_old.hours == 6) & (s_old.elevation == 2801) &
                (s_old.scale == 1.0) & (s_old.guard == 12) & (s_old.tes_supply == False)].iloc[0]
    r_o = s_old[(s_old.fluid == 'therminol_vp1') & (s_old.weather == 'tmy') &
                (s_old.strategy == 'steady') & (s_old.minimum == 12) &
                (s_old.hours == 3) & (s_old.elevation == 2801) &
                (s_old.scale == 1.0) & (s_old.guard == 12) & (s_old.tes_supply == False)].iloc[0]
    ms_rec = pd.read_csv(REV_OLD / 'cases' / f'{r_s.case_id}-monthly.csv').sort_values('month')
    mo_rec = pd.read_csv(REV_OLD / 'cases' / f'{r_o.case_id}-monthly.csv').sort_values('month')

    ms_d1 = md1[md1['case_label'] == 'salt_6h'].sort_values('month').reset_index(drop=True)
    mo_d1 = md1[md1['case_label'] == 'oil_opt_h'].sort_values('month').reset_index(drop=True)

    rec_s = ms_rec['receiver_heat_J'].values / 3.6e9
    hdr_s = ms_d1['receiver_heat_MWh'].values - rec_s
    tnk_s = ms_d1['tank_heat_MWh'].values

    rec_o = mo_rec['receiver_heat_J'].values / 3.6e9
    hdr_o = mo_d1['receiver_heat_MWh'].values - rec_o
    tnk_o = mo_d1['tank_heat_MWh'].values

    fig, axes = plt.subplots(1, 2, figsize=(PRINT_W_IN, 3.35))
    months = np.arange(1, 13)

    # (a) Salt 6 h
    ax = axes[0]
    ax.bar(months, rec_s, width=0.68, color=C_SALT, edgecolor=C_DARK, lw=0.4,
           label=f'Receiver ({rec_s.sum():.1f})')
    ax.bar(months, hdr_s, width=0.68, bottom=rec_s, color=C_SALT_L, edgecolor=C_DARK, lw=0.4,
           label=f'Header ({hdr_s.sum():.1f})')
    ax.bar(months, tnk_s, width=0.68, bottom=rec_s + hdr_s, color=C_LGRAY, edgecolor=C_DARK, lw=0.4,
           label=f'Tank ({tnk_s.sum():.1f})')
    ax.set_ylim(0, 36.5)
    ax.set_xticks([1, 3, 5, 7, 9, 11])
    ax.set(xlabel='Month', ylabel='Heating electricity (MWh)',
           title='(a) Solar Salt (6 h, 238 °C)')
    tot_s = rec_s.sum() + hdr_s.sum() + tnk_s.sum()
    ax.text(0.5, 0.96, f'Rec.+Hdr: {(rec_s.sum()+hdr_s.sum()):.1f} MWh/yr\nTotal: {tot_s:.1f} MWh/yr',
            transform=ax.transAxes, ha='center', va='top', fontsize=7.8,
            bbox=dict(boxstyle='round,pad=0.22', fc='#F4F9FD', ec=C_SALT, lw=0.7))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.77), fontsize=6.9, ncol=2,
              columnspacing=0.6, handlelength=1.2, framealpha=0.94)
    ax.grid(True, axis='y')

    # (b) Oil 3 h (own scale for seasonal visibility)
    ax = axes[1]
    ax.bar(months, rec_o, width=0.68, color=C_OIL, edgecolor=C_DARK, lw=0.4,
           label=f'Rec. ({rec_o.sum():.2f})')
    ax.bar(months, hdr_o, width=0.68, bottom=rec_o, color=C_OIL_L, edgecolor=C_DARK, lw=0.4,
           label=f'Hdr ({hdr_o.sum():.2f})')
    ax.bar(months, tnk_o, width=0.68, bottom=rec_o + hdr_o, color=C_LGRAY, edgecolor=C_DARK, lw=0.4,
           label=f'Tank ({tnk_o.sum():.1f})')
    ax.set_ylim(0, 3.65)
    ax.set_xticks([1, 3, 5, 7, 9, 11])
    ax.set(xlabel='Month', ylabel='Heating electricity (MWh)',
           title='(b) VP-1 Oil (3 h, 12 °C; zoom)')
    tot_o = rec_o.sum() + hdr_o.sum() + tnk_o.sum()
    ax.text(0.5, 0.96, f'Rec.+Hdr: {(rec_o.sum()+hdr_o.sum()):.1f} MWh/yr\nTotal: {tot_o:.1f} MWh/yr',
            transform=ax.transAxes, ha='center', va='top', fontsize=7.8,
            bbox=dict(boxstyle='round,pad=0.22', fc='#FEF5EE', ec=C_OIL, lw=0.7))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.77), fontsize=6.9, ncol=2,
              columnspacing=0.6, handlelength=1.2, framealpha=0.94)
    ax.grid(True, axis='y')

    fig.tight_layout(pad=0.6)
    return fig


# ---------------------------------------------------------------------------
# Figure 6: LCOE_net vs Storage Duration (0..12 h)
# ---------------------------------------------------------------------------
def build_figure_6() -> plt.Figure:
    t2 = pd.read_csv(P3_CORE / 'table2_physical_d1.csv')
    t2 = t2[t2['optical_scale'] == 1.0].copy()
    t2['LCOE_r2_net'] = _price_r2_series(t2, 'net', c_P_hx=220.0, sm=2.5)

    fig, axes = plt.subplots(1, 2, figsize=(PRINT_W_IN, 3.35))

    # (a) Clear-sky / off
    ax = axes[0]
    vals_a = []
    for fluid, lbl, col, mk in [('solar_salt', 'Salt (off)', C_SALT, 'o'),
                                ('therminol_vp1', 'Oil (off)', C_OIL, 's')]:
        sub = t2[(t2['weather'] == 'clear') & (t2['strategy'] == 'none') & (t2['fluid'] == fluid)].sort_values('hours')
        ax.plot(sub['hours'], sub['LCOE_r2_net'], f'{mk}-', color=col, lw=1.6, ms=3.8, label=lbl)
        vals_a.extend(sub['LCOE_r2_net'].to_numpy().tolist())
        best = sub.loc[sub['LCOE_r2_net'].idxmin()]
        ax.scatter([best['hours']], [best['LCOE_r2_net']], color=col, edgecolor=C_DARK, s=46, zorder=5)
        if fluid == 'solar_salt':
            ax.annotate(f"{int(best['hours'])} h: {best['LCOE_r2_net']:.1f}",
                        xy=(best['hours'], best['LCOE_r2_net']),
                        xytext=(best['hours'] + 0.5, best['LCOE_r2_net'] - 32),
                        fontsize=8.1, fontweight='bold', color=col)
        else:
            ax.annotate(f"{int(best['hours'])} h: {best['LCOE_r2_net']:.1f}",
                        xy=(best['hours'], best['LCOE_r2_net']),
                        xytext=(best['hours'] + 0.35, best['LCOE_r2_net'] + 56),
                        fontsize=8.1, fontweight='bold', color=col,
                        arrowprops=dict(arrowstyle='->', color=col, lw=0.9))
    ax.set_xticks(range(0, 13, 3))
    ax.set_ylim(min(vals_a) - 45, max(vals_a) + 45)
    ax.set(xlabel='Storage duration (h)', ylabel='LCOE$_{\\mathrm{net}}$ (CNY/MWh)',
           title='(a) Clear sky; heating off')
    ax.grid(True)
    ax.legend(loc='upper right', frameon=True)

    # (b) Golmud TMY: off vs steady
    ax = axes[1]
    styles = [
        ('solar_salt', 'none', 'Salt (off)', C_SALT_L, '--', 'o', 3.0),
        ('therminol_vp1', 'none', 'Oil (off)', C_OIL_L, '--', 's', 3.0),
        ('solar_salt', 'steady', 'Salt (steady)', C_SALT, '-', 'o', 3.8),
        ('therminol_vp1', 'steady', 'Oil (steady)', C_OIL, '-', 's', 3.8),
    ]
    bests = {}
    vals_b = []
    for fluid, strat, lbl, col, ls, mk, ms in styles:
        sub = t2[(t2['weather'] == 'tmy') & (t2['strategy'] == strat) & (t2['fluid'] == fluid)].sort_values('hours')
        ax.plot(sub['hours'], sub['LCOE_r2_net'], linestyle=ls, marker=mk, color=col,
                lw=1.7 if strat == 'steady' else 1.2, ms=ms, label=lbl)
        vals_b.extend(sub['LCOE_r2_net'].to_numpy().tolist())
        if strat == 'steady':
            best = sub.loc[sub['LCOE_r2_net'].idxmin()]
            ax.scatter([best['hours']], [best['LCOE_r2_net']], color=col, edgecolor=C_DARK, s=52, zorder=5)
            bests[fluid] = best

    s_b = bests['solar_salt']
    o_b = bests['therminol_vp1']
    ax.annotate(f"{int(s_b['hours'])} h Salt:\n{s_b['LCOE_r2_net']:.1f}",
                xy=(s_b['hours'], s_b['LCOE_r2_net']), xytext=(s_b['hours'] - 2.4, s_b['LCOE_r2_net'] + 58),
                fontsize=8.2, fontweight='bold', color=C_SALT,
                arrowprops=dict(arrowstyle='->', color=C_SALT, lw=1.0))
    ax.annotate(f"{int(o_b['hours'])} h Oil:\n{o_b['LCOE_r2_net']:.1f}",
                xy=(o_b['hours'], o_b['LCOE_r2_net']), xytext=(o_b['hours'] + 0.1, o_b['LCOE_r2_net'] - 55), ha='center',
                fontsize=8.2, fontweight='bold', color=C_OIL,
                arrowprops=dict(arrowstyle='->', color=C_OIL, lw=1.0))

    ax.set_xticks(range(0, 13, 3))
    ax.set_ylim(min(vals_b) - 85, max(vals_b) + 45)
    ax.set(xlabel='Storage duration (h)', ylabel='LCOE$_{\\mathrm{net}}$ (CNY/MWh)',
           title='(b) Golmud TMY: off vs steady')
    ax.grid(True)
    ax.legend(loc='upper right', fontsize=7.6, frameon=True, framealpha=0.93)

    fig.tight_layout(pad=0.55)
    return fig


# ---------------------------------------------------------------------------
# Figure 7: All 5 Freeze-Protection Policies (LCOE & Re-optimized T_min*)
# ---------------------------------------------------------------------------
def build_figure_7() -> plt.Figure:
    df = pd.read_csv(P3_CORE / 't1_five_policies_parity.csv')
    policies = ['steady', 'transient_inertia', 'transient_tes_supply', 'recirc_cold_tank', 'drain_refill']
    plabels = ['Steady\nelectric', 'Night\nsetback', 'TES\ndisch.', 'Cold-tank\nrecirc.', 'Nightly\ndrain–refill']

    fig, axes = plt.subplots(
        2, 1, figsize=(PRINT_W_IN, 6.15),
        gridspec_kw={'height_ratios': [1.05, 1.02]},
    )

    # (a) 238 C Salt 6h LCOE (net & export) vs best Oil 3h
    ax = axes[0]
    ref = df[df['basis'] == 'd1_header']
    net_vals = [float(ref[(ref['metric'] == 'net') & (ref['salt_policy'] == p)]['salt_238_6h_LCOE_CNY_MWh'].iloc[0]) for p in policies]
    exp_vals = [float(ref[(ref['metric'] == 'export') & (ref['salt_policy'] == p)]['salt_238_6h_LCOE_CNY_MWh'].iloc[0]) for p in policies]
    oil_net = float(ref[ref['metric'] == 'net']['oil_best_LCOE_CNY_MWh'].iloc[0])
    oil_exp = float(ref[ref['metric'] == 'export']['oil_best_LCOE_CNY_MWh'].iloc[0])

    x = np.arange(len(policies))
    w = 0.34
    b1 = ax.bar(x - w / 2, net_vals, w, color=C_SALT, edgecolor=C_DARK, lw=0.7, label='Salt 238 °C 6 h (LCOE$_{\\mathrm{net}}$)')
    b2 = ax.bar(x + w / 2, exp_vals, w, color=C_SALT_L, edgecolor=C_DARK, lw=0.7, hatch='//', label='Salt 238 °C 6 h (LCOE$_{\\mathrm{exp}}$)')
    ax.axhline(oil_net, color=C_OIL, ls='-', lw=1.6, label=f'Best Oil 3 h net ({oil_net:.1f})')
    ax.axhline(oil_exp, color=C_OIL_L, ls='--', lw=1.5, label=f'Best Oil 3 h exp ({oil_exp:.1f})')

    for b in list(b1):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 - 0.04, h + 4.5, f'{h:.1f}', ha='center', va='bottom',
                fontsize=6.6, bbox=dict(boxstyle='square,pad=0.04', fc='white', ec='none', alpha=0.80))
    for b in list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 + 0.04, h + 4.5, f'{h:.1f}', ha='center', va='bottom',
                fontsize=6.6, bbox=dict(boxstyle='square,pad=0.04', fc='white', ec='none', alpha=0.80))

    ax.set_xticks(x)
    ax.set_xticklabels(plabels, fontsize=8.4)
    ax.set_xlim(-0.5, 4.5)
    y_min_a = min(min(net_vals), min(exp_vals), oil_net, oil_exp) - 35.0
    y_max_a = max(max(net_vals), max(exp_vals), oil_net, oil_exp) + 80.0
    ax.set_ylim(y_min_a, y_max_a)
    ax.set(ylabel='LCOE at 238 °C (CNY/MWh)',
           title='(a) Five-policy 238 °C Salt 6 h LCOE vs. best VP-1 oil (3 h)')
    ax.grid(True, axis='y')
    ax.legend(loc='upper left', ncol=2, fontsize=7.3, frameon=True, framealpha=0.94)

    # (b) 4 x 5 Diverging regime-margin heatmap aligned with policies above
    ax2 = axes[1]
    row_specs = [
        ('d1_header', 'net', 'Header 60 m\n(Net)'),
        ('d1_header', 'export', 'Header 60 m\n(Export)'),
        ('receiver_only', 'net', 'Rec.-only\n(Net)'),
        ('receiver_only', 'export', 'Rec.-only\n(Export)'),
    ]
    mat = np.zeros((len(row_specs), len(policies)))
    cells = []
    for r, (basis, metric, _) in enumerate(row_specs):
        row_cells = []
        sub = df[(df['basis'] == basis) & (df['metric'] == metric)]
        for c, p in enumerate(policies):
            rec = sub[sub['salt_policy'] == p].iloc[0]
            delta = float(rec['salt_238_6h_LCOE_CNY_MWh']) - float(rec['oil_best_LCOE_CNY_MWh'])
            mat[r, c] = delta
            row_cells.append({
                'status': str(rec['status']),
                't_min': rec['parity_T_min_C'],
                't_g': rec['parity_T_g_C'],
                'delta': delta,
            })
        cells.append(row_cells)

    cmap = LinearSegmentedColormap.from_list(
        'salt_oil_div',
        ['#005A8D', '#2B8CBE', '#C6E2F5', '#FFFFFF', '#FDE0C2', '#E8833A', '#B84A00'],
    )
    norm = TwoSlopeNorm(vmin=-85.0, vcenter=0.0, vmax=65.0)
    im = ax2.imshow(mat, cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')

    for x_sep in [0.5, 1.5, 2.5, 3.5]:
        ax2.axvline(x_sep, color='white', lw=1.6, zorder=4)
    for y_sep in [0.5, 2.5]:
        ax2.axhline(y_sep, color='white', lw=1.6, zorder=4)
    ax2.axhline(1.5, color='#333333', lw=1.4, zorder=5)

    for r in range(len(row_specs)):
        for c in range(len(policies)):
            info = cells[r][c]
            val = info['delta']
            txt_col = 'white' if (val <= -48.0 or val >= 45.0) else C_DARK
            delta_str = f'−{abs(val):.1f}' if val < 0 else f'+{val:.1f}'
            if info['status'] == 'ROOT_FOUND':
                t_min = float(info['t_min'])
                t_g = float(info['t_g'])
                ax2.add_patch(
                    Rectangle((c - 0.455, r - 0.445), 0.91, 0.89,
                              fill=False, edgecolor=C_DARK, linewidth=1.7, zorder=6)
                )
                ax2.text(c, r - 0.19, f'{t_min:.1f} °C', ha='center', va='center',
                         fontsize=7.3, fontweight='bold', color=txt_col, zorder=7)
                ax2.text(c, r + 0.05, f'($T_g^*$ {t_g:.1f} °C)', ha='center', va='center',
                         fontsize=5.9, color=txt_col, zorder=7)
                sub_col = '#F0F0F0' if txt_col == 'white' else '#444444'
                ax2.text(c, r + 0.27, f'Δ {delta_str}', ha='center', va='center',
                         fontsize=5.8, color=sub_col, zorder=7)
            elif info['status'] == 'SALT_ALWAYS_CHEAPER':
                ax2.text(c, r - 0.13, 'Salt < Oil', ha='center', va='center',
                         fontsize=7.0, fontweight='bold', color=txt_col, zorder=7)
                ax2.text(c, r + 0.17, delta_str, ha='center', va='center',
                         fontsize=6.7, color=txt_col, zorder=7)
            else:
                ax2.text(c, r - 0.13, 'Oil < Salt', ha='center', va='center',
                         fontsize=7.0, fontweight='bold', color=txt_col, zorder=7)
                ax2.text(c, r + 0.17, delta_str, ha='center', va='center',
                         fontsize=6.7, color=txt_col, zorder=7)

    ax2.set_xticks(range(len(policies)))
    ax2.set_xticklabels(plabels, fontsize=8.4)
    ax2.set_yticks(range(len(row_specs)))
    ax2.set_yticklabels([r[2] for r in row_specs], fontsize=7.9)
    ax2.set_xlim(-0.5, 4.5)
    ax2.set_ylim(3.5, -0.5)
    ax2.tick_params(axis='both', length=0)
    ax2.set_title('(b) Parity regime & 238 °C LCOE gap across boundaries (90–240 °C)', pad=15)
    ax2.text(
        0.5, 1.025,
        'Boxed: finite parity $T_{\\min}^*$ ($T_g^* = T_{\\min}^* + 12$ K); unboxed: one route cheaper across 90–240 °C',
        transform=ax2.transAxes, ha='center', va='bottom', fontsize=6.4, color=C_GRAY,
    )

    fig.subplots_adjust(left=0.20, right=0.97, top=0.935, bottom=0.14, hspace=0.44)
    pos2 = ax2.get_position()
    cax = fig.add_axes([pos2.x0, 0.055, pos2.width, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-80, -60, -40, -20, 0, 20, 40, 60])
    cb.set_label(
        '238 °C LCOE gap, $\\Delta\\mathrm{LCOE} = \\mathrm{Salt\\ 6\\ h} - \\mathrm{Oil\\ 3\\ h}$ (CNY/MWh)'
        '  [Blue: Salt cheaper | Orange: Oil cheaper]',
        fontsize=6.7, labelpad=2.5,
    )
    cb.ax.tick_params(labelsize=7.3)
    return fig


# ---------------------------------------------------------------------------
# Figure 8: Reference LCOE Envelopes, Crossings & Allowable Cost Change (2 panels)
# ---------------------------------------------------------------------------
def build_figure_8() -> plt.Figure:
    curve = pd.read_csv(P3_CORE / 'allowable_cost_curve_d1.csv')
    wf = pd.read_csv(P3_CORE / 'd1_bridge_waterfall.csv')
    r_net = wf[(wf['step'] == 'r2_reconstructed_reference') & (wf['metric'] == 'net')].iloc[0]
    r_exp = wf[(wf['step'] == 'r2_reconstructed_reference') & (wf['metric'] == 'export')].iloc[0]
    t_net = float(r_net['parity_T_min_C'])
    t_exp = float(r_exp['parity_T_min_C'])

    fig, axes = plt.subplots(2, 1, figsize=(PRINT_W_IN, 5.45), gridspec_kw={'height_ratios': [1.12, 0.96]})

    # (a) LCOE envelopes vs T_min
    ax1 = axes[0]
    tau = curve['tau_C'].values
    s_net = curve['salt_LCOE_net_CNY_MWh'].values
    s_exp = curve['salt_LCOE_export_CNY_MWh'].values
    o_net = float(curve['oil_best_LCOE_net_CNY_MWh'].iloc[0])
    o_exp = float(curve['oil_best_LCOE_export_CNY_MWh'].iloc[0])

    ax1.plot(tau, s_net, '-', color=C_SALT, lw=2.2, label='Salt envelope (net-energy)')
    ax1.plot(tau, s_exp, '--', color=C_SALT_L, lw=2.0, label='Salt envelope (export-based)')
    ax1.axhline(o_net, color=C_OIL, ls='-', lw=1.8, label=f'Best Oil 3 h net ({o_net:.1f})')
    ax1.axhline(o_exp, color=C_OIL_L, ls='--', lw=1.7, label=f'Best Oil 3 h export ({o_exp:.1f})')

    ax1.scatter([t_net], [o_net], color=C_SALT, edgecolor=C_DARK, s=65, zorder=6)
    ax1.scatter([t_exp], [o_exp], color=C_SALT_L, edgecolor=C_DARK, s=65, zorder=6)
    ax1.axvline(t_net, color=C_SALT, ls=':', lw=1.2)
    ax1.axvline(t_exp, color=C_SALT_L, ls=':', lw=1.2)

    ax1.annotate(f'Net crossing\n{t_net:.1f} °C', xy=(t_net, o_net), xytext=(t_net - 38.0, o_net + 38.0),
                 fontsize=8.1, fontweight='bold', color=C_SALT,
                 arrowprops=dict(arrowstyle='->', color=C_SALT, lw=1.1))
    ax1.annotate(f'Export crossing\n{t_exp:.1f} °C', xy=(t_exp, o_exp), xytext=(t_exp - 28.0, o_exp - 42.0),
                 fontsize=8.1, fontweight='bold', color='#1B4F72',
                 arrowprops=dict(arrowstyle='->', color='#1B4F72', lw=1.1))

    y_lo = min(s_net.min(), s_exp.min(), o_exp - 50.0) - 10.0
    y_hi = max(s_net.max(), s_exp.max(), o_net + 48.0) + 12.0
    ax1.set_xlim(90, 240)
    ax1.set_ylim(y_lo, y_hi)
    ax1.set(ylabel='LCOE (CNY/MWh)',
            title='(a) LCOE envelopes vs $T_{\\min}$: net (solid) vs export (dashed)')
    ax1.grid(True)
    ax1.legend(loc='upper left', fontsize=7.2, frameon=True, framealpha=0.94)

    ax1_top = ax1.twiny()
    ax1_top.set_xlim(90 + GUARD_K, 240 + GUARD_K)
    ax1_top.set_xlabel('Guard temperature $T_g = T_{\\min} + 12$ K (°C)', fontsize=9.0)

    # (b) Allowable System Cost Curve delta_Ca / Ca (%)
    ax2 = axes[1]
    dca_net = curve['delta_Ca_over_Ca_net_pct'].values
    dca_exp = curve['delta_Ca_over_Ca_export_pct'].values
    ax2.plot(tau, dca_net, '-', color=C_SALT, lw=2.2, label='Net-energy $\\Delta C_a / C_a$')
    ax2.plot(tau, dca_exp, '--', color=C_SALT_L, lw=2.0, label='Export-based $\\Delta C_a / C_a$')
    ax2.axhline(0.0, color=C_DARK, ls='-', lw=0.9)
    ax2.axvline(t_net, color=C_SALT, ls=':', lw=1.2)
    ax2.axvline(t_exp, color=C_SALT_L, ls=':', lw=1.2)
    ax2.scatter([t_net, t_exp], [0.0, 0.0], color=[C_SALT, C_SALT_L], edgecolor=C_DARK, s=55, zorder=6)

    y2_lo = min(float(dca_net.min()), float(dca_exp.min())) - 2.5
    y2_hi = max(float(dca_net.max()), float(dca_exp.max())) + 4.0
    ax2.annotate(f'+{dca_net[0]:.1f}% net\n+{dca_exp[0]:.1f}% exp',
                 xy=(90.5, dca_net[0]), xytext=(99, max(dca_net[0] - 8.0, 2.0)),
                 fontsize=7.9, color=C_DARK,
                 arrowprops=dict(arrowstyle='->', color=C_GRAY, lw=0.8))
    ax2.text(237.5, y2_lo + 0.7, f'{dca_net[-1]:.1f}% net / {dca_exp[-1]:.1f}% exp',
             fontsize=7.9, ha='right', va='bottom', color=C_DARK)
    ax2.set_xlim(90, 240)
    ax2.set_ylim(y2_lo, y2_hi)
    ax2.set(xlabel='Assumed minimum operating temperature $T_{\\min}$ (°C)',
            ylabel='Allowable cost change (%)',
            title='(b) Allowable annualised system cost change $\\Delta C_a / C_a$')
    ax2.grid(True)
    ax2.legend(loc='lower left', fontsize=8.1, frameon=True)

    fig.tight_layout(pad=0.65)
    return fig


# ---------------------------------------------------------------------------
# Figure 9: Optimal Storage Hours vs T_min (SM=2.0/2.5/3.0) & 49x2 Distribution
# ---------------------------------------------------------------------------
def build_figure_9() -> plt.Figure:
    sm_df = pd.read_csv(P3_PLANT / 't3_solar_multiple_sm20_25_30.csv')
    cg = pd.read_csv(P3_CORE / 'cost_grid_49x2_d1.csv')

    ps = sm_df[
        (sm_df['row_type'] == 'parity_summary')
        & (sm_df['scenario'] == 'd1_header')
        & (sm_df['c_P_CNY_kWth'] == 220.0)
    ].copy()

    sm_vals = [2.0, 2.5, 3.0]
    salt_h, oil_h = [], []
    net_t, exp_t, exp_stat = [], [], []
    for sm_v in sm_vals:
        rn = ps[(ps['SM'] == sm_v) & (ps['metric'] == 'net')].iloc[0]
        re = ps[(ps['SM'] == sm_v) & (ps['metric'] == 'export')].iloc[0]
        salt_h.append(int(round(float(rn['salt_opt_hours']))))
        oil_h.append(int(round(float(rn['oil_opt_hours']))))
        net_t.append(float(rn['parity_T_min_C']))
        exp_stat.append(str(re['status']))
        exp_t.append(float(re['parity_T_min_C']) if str(re['status']) == 'ROOT_FOUND' else np.nan)

    fig, (ax_a, ax_b) = plt.subplots(
        2, 1, figsize=(PRINT_W_IN, 5.25),
        gridspec_kw={'height_ratios': [1.0, 1.08]},
    )

    # (a) Solar-multiple scaling: optimal storage (bars) + parity T_min* (lines)
    x_sm = np.arange(len(sm_vals))
    bw = 0.28
    b_s = ax_a.bar(
        x_sm - 0.16, salt_h, bw, color=C_SALT, alpha=0.82,
        edgecolor=C_DARK, lw=0.7, label='Salt opt. storage (h)', zorder=2,
    )
    b_o = ax_a.bar(
        x_sm + 0.16, oil_h, bw, color=C_OIL, alpha=0.82,
        edgecolor=C_DARK, lw=0.7, label='Oil opt. storage (h)', zorder=2,
    )
    for bar, h in zip(b_s, salt_h):
        if h >= 5:
            ax_a.text(bar.get_x() + bar.get_width() / 2, h - 0.55, f'{h} h',
                      ha='center', va='top', fontsize=7.6, fontweight='bold', color='white', zorder=4)
        else:
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f'{h} h',
                      ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=C_SALT, zorder=4)
    for bar, h in zip(b_o, oil_h):
        ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f'{h} h',
                  ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=C_OIL, zorder=4)

    ax_a.set_xticks(x_sm)
    ax_a.set_xticklabels(['SM = 2.0', 'SM = 2.5\n(baseline)', 'SM = 3.0'], fontsize=8.6)
    ax_a.set_xlim(-0.52, 2.72)
    ax_a.set_ylim(0, 11.4)
    ax_a.set_yticks([0, 2, 4, 6, 8])
    ax_a.set_ylabel('Optimal storage (h)')
    ax_a.grid(True, axis='y', zorder=0)

    ax_ar = ax_a.twinx()
    ax_ar.axhspan(240.0, 290.0, color='#EBF5FB', alpha=0.55, zorder=0)
    ax_ar.axhline(240.0, color=C_GRAY, ls=':', lw=0.85, zorder=1)
    ax_ar.plot(x_sm, net_t, color=C_DARK, marker='o', ms=5.8, lw=1.8,
               label='Net parity $T_{\\min}^*$ (°C)', zorder=6)

    exp_y_fin = [y for y, st in zip(exp_t, exp_stat) if st == 'ROOT_FOUND']
    exp_x_fin = [x for x, st in zip(x_sm, exp_stat) if st == 'ROOT_FOUND']
    ax_ar.plot(exp_x_fin, exp_y_fin, color=C_PURP, marker='D', ms=5.2, lw=1.6, ls='--',
               label='Export parity $T_{\\min}^*$ (°C)', zorder=6)
    if exp_stat[-1] == 'SALT_ALWAYS_CHEAPER':
        y_s_mark = 248.0
        ax_ar.plot([x_sm[1], x_sm[2]], [exp_t[1], y_s_mark], color=C_PURP, lw=1.2, ls=':', zorder=5)
        ax_ar.scatter([x_sm[2]], [y_s_mark], color=C_PURP, marker='^', s=58,
                      edgecolor=C_DARK, lw=0.7, zorder=7)
        ax_ar.text(x_sm[2] + 0.04, y_s_mark + 5.0, 'Exp: S (>240 °C)',
                   ha='center', va='bottom', fontsize=7.0, fontweight='bold', color=C_PURP, zorder=7)

    # Carefully placed non-overlapping parity temperature callouts
    ax_ar.text(x_sm[0] + 0.16, net_t[0] + 5.0, f'Net: {net_t[0]:.1f} °C',
               ha='left', va='bottom', fontsize=7.0, fontweight='bold', color=C_DARK,
               bbox=dict(boxstyle='square,pad=0.06', fc='white', ec='none', alpha=0.88), zorder=7)
    ax_ar.text(x_sm[0] + 0.32, exp_t[0] - 4.0, f'Exp: {exp_t[0]:.1f} °C',
               ha='left', va='top', fontsize=7.0, fontweight='bold', color=C_PURP,
               bbox=dict(boxstyle='square,pad=0.06', fc='white', ec='none', alpha=0.88), zorder=7)

    ax_ar.text(x_sm[1] + 0.10, net_t[1] - 5.5, f'Net: {net_t[1]:.1f} °C',
               ha='left', va='top', fontsize=7.0, fontweight='bold', color=C_DARK,
               bbox=dict(boxstyle='square,pad=0.06', fc='white', ec='none', alpha=0.88), zorder=7)
    ax_ar.text(x_sm[1] - 0.08, exp_t[1] + 4.5, f'Exp: {exp_t[1]:.1f} °C',
               ha='right', va='bottom', fontsize=7.0, fontweight='bold', color=C_PURP,
               bbox=dict(boxstyle='square,pad=0.06', fc='white', ec='none', alpha=0.88), zorder=7)

    ax_ar.text(x_sm[2] + 0.06, net_t[2] - 4.5, f'Net: {net_t[2]:.1f} °C',
               ha='left', va='top', fontsize=7.0, fontweight='bold', color=C_DARK,
               bbox=dict(boxstyle='square,pad=0.06', fc='white', ec='none', alpha=0.88), zorder=7)

    ax_ar.set_ylim(140, 290)
    ax_ar.set_yticks([150, 175, 200, 225, 250, 275])
    ax_ar.set_ylabel('Parity $T_{\\min}^*$ (°C)')
    ax_a.set_title('(a) Solar-multiple scaling: optimal storage & parity $T_{\\min}^*$ ($c_P=220$)')

    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_ar.get_legend_handles_labels()
    ax_ar.legend(h1 + h2, l1 + l2, loc='upper left', ncol=2, fontsize=6.6,
                 frameon=True, framealpha=0.96, columnspacing=0.9, handletextpad=0.45)

    # (b) Optimal storage duration vs TES unit-cost multiplier (SM = 2.5, 49 cost grid)
    net_cg = cg[cg['metric'] == 'net']
    s_grp = net_cg.groupby('salt_mult')[['salt_opt_hours_90', 'salt_opt_hours_240']].first().sort_index()
    o_grp = net_cg.groupby('oil_mult')['oil_opt_hours'].first().sort_index()

    mults = s_grp.index.to_numpy(dtype=float)
    xi = np.arange(len(mults))
    s_lo = s_grp['salt_opt_hours_90'].to_numpy(dtype=float)
    s_hi = s_grp['salt_opt_hours_240'].to_numpy(dtype=float)
    o_hr = o_grp.loc[mults].to_numpy(dtype=float)

    ax_b.axvline(2.0, color=C_GRAY, ls=':', lw=0.9, zorder=1)
    ax_b.fill_between(xi, s_lo, s_hi, color=C_SALT, alpha=0.16, zorder=2,
                      label='Direct Salt: 90–240 °C span (0–1 h)')
    ax_b.plot(xi, s_lo, color=C_SALT, marker='o', ms=5.8, lw=2.0, zorder=5,
              label='Direct Salt (90 °C floor, net = exp)')
    ax_b.plot(xi, s_hi, color=C_SALT_L, marker='o', mfc='white', ms=4.5, lw=1.35, ls='--', zorder=4,
              label='Direct Salt (240 °C, net)')
    ax_b.plot(xi, o_hr, color=C_OIL, marker='s', ms=5.4, lw=2.0, zorder=5,
              label='Indirect Oil (12 °C, net = exp)')

    for i, (x_i, vlo, vhi, vo) in enumerate(zip(xi, s_lo, s_hi, o_hr)):
        if vhi > vlo:
            ax_b.text(x_i, vhi + 0.28, f'{int(round(vhi))}', ha='center', va='bottom',
                      fontsize=7.3, fontweight='bold', color=C_SALT_L)
            ax_b.text(x_i, vlo - 0.34, f'{int(round(vlo))}', ha='center', va='top',
                      fontsize=7.6, fontweight='bold', color=C_SALT)
        else:
            ax_b.text(x_i, vlo + 0.28, f'{int(round(vlo))}', ha='center', va='bottom',
                      fontsize=7.6, fontweight='bold', color=C_SALT)
        dy_o = -0.35 if (vo > 0 and abs(vo - vlo) <= 1.2) else 0.26
        va_o = 'top' if dy_o < 0 else 'bottom'
        if i == 2:
            dy_o, va_o = -0.36, 'top'
        ax_b.text(x_i, vo + dy_o, f'{int(round(vo))}', ha='center', va=va_o,
                  fontsize=7.6, fontweight='bold', color=C_OIL)

    ax_b.text(4.5, 1.35, 'Oil drops to 0 h ($\\geq 1.25\\times$)\n$\\rightarrow$ parity plateau in Fig. 9',
              ha='center', va='center', fontsize=7.0, color=C_OIL,
              bbox=dict(boxstyle='round,pad=0.22', fc='#FEF5EE', ec=C_OIL_L, lw=0.7))

    ax_b.set_xticks(xi)
    ax_b.set_xticklabels(['0.5×', '0.75×', '1.0×\n(base)', '1.25×', '1.5×', '2.0×', '3.0×'], fontsize=8.4)
    ax_b.set_xlim(-0.35, 6.35)
    ax_b.set_ylim(-0.7, 10.8)
    ax_b.set_yticks(range(0, 9, 1))
    ax_b.set_xlabel('TES unit-cost multiplier (1.0×: Salt = 100, Oil = 217 CNY/kWh$_{\\mathrm{th}}$)')
    ax_b.set_ylabel('Optimal storage (h)')
    ax_b.set_title('(b) Optimal storage duration vs. TES cost multiplier (SM = 2.5)')
    ax_b.grid(True, axis='y', zorder=0)
    ax_b.legend(loc='upper right', fontsize=6.6, borderpad=0.35, labelspacing=0.30,
                frameon=True, framealpha=0.96)

    fig.subplots_adjust(left=0.11, right=0.88, top=0.93, bottom=0.11, hspace=0.45)
    return fig


# ---------------------------------------------------------------------------
# Figure 10: Stacked 7x7 Parity Heatmaps (Net & Export, c_P=280)
# ---------------------------------------------------------------------------
def build_figure_10() -> plt.Figure:
    cg = pd.read_csv(P3_CORE / 'cost_grid_49x2_d1.csv')
    gaps = pd.read_csv(P3_CORE / 'so_noncrossing_gaps_d1.csv')

    roots = cg[cg['status'] == 'ROOT_FOUND']['parity_T_min_C'].astype(float)
    vmin, vmax = float(roots.min()), float(roots.max())
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#F2F2F2')

    n_net = int((cg[cg['metric'] == 'net']['status'] == 'ROOT_FOUND').sum())
    s_net = int((cg[cg['metric'] == 'net']['status'] == 'SALT_ALWAYS_CHEAPER').sum())
    o_net = int((cg[cg['metric'] == 'net']['status'] == 'OIL_ALWAYS_CHEAPER').sum())
    n_exp = int((cg[cg['metric'] == 'export']['status'] == 'ROOT_FOUND').sum())
    s_exp = int((cg[cg['metric'] == 'export']['status'] == 'SALT_ALWAYS_CHEAPER').sum())
    o_exp = int((cg[cg['metric'] == 'export']['status'] == 'OIL_ALWAYS_CHEAPER').sum())

    fig, axes = plt.subplots(2, 1, figsize=(PRINT_W_IN, 7.35), sharex=True)
    panels = [
        ('net', f'(a) Net-energy ($c_P=220$): {n_net} roots, {s_net} S, {o_net} O'),
        ('export', f'(b) Export-based ($c_P=220$): {n_exp} roots, {s_exp} S, {o_exp} O'),
    ]

    for ax, (metric, ttl) in zip(axes, panels):
        sub = cg[cg['metric'] == metric]
        ms = sorted(sub['salt_mult'].unique())
        mo = sorted(sub['oil_mult'].unique())
        grid = np.full((len(mo), len(ms)), np.nan)
        for _, row in sub.iterrows():
            if row['status'] == 'ROOT_FOUND':
                grid[mo.index(row['oil_mult']), ms.index(row['salt_mult'])] = float(row['parity_T_min_C'])

        im = ax.imshow(grid, origin='lower', aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
        for i, m_o in enumerate(mo):
            for j, m_s in enumerate(ms):
                row = sub[(sub['salt_mult'] == m_s) & (sub['oil_mult'] == m_o)].iloc[0]
                if row['status'] == 'ROOT_FOUND':
                    val = float(row['parity_T_min_C'])
                    frac = (val - vmin) / (vmax - vmin)
                    txt_col = 'white' if frac < 0.60 else '#111111'
                    is_ref = (abs(m_s - 1.0) < 1e-9 and abs(m_o - 1.0) < 1e-9)
                    ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                            fontsize=9.3, fontweight='bold' if is_ref else 'normal', color=txt_col)
                else:
                    is_s = str(row['status']).startswith('SALT')
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                           facecolor='#D6EAF8' if is_s else '#FDEBD0',
                                           edgecolor='white', lw=0.6, zorder=1))
                    ax.text(j, i, 'S' if is_s else 'O', ha='center', va='center',
                            fontsize=10.0, fontweight='bold',
                            color=C_SALT if is_s else C_OIL, zorder=2)

        j0, i0 = ms.index(1.0), mo.index(1.0)
        ax.add_patch(Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, fill=False,
                               edgecolor='#000000', lw=2.3, zorder=4))
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([f'{m:g}' for m in ms], fontsize=9.5)
        ax.set_yticks(range(len(mo)))
        ax.set_yticklabels([f'{m:g}' for m in mo], fontsize=9.5)
        ax.set_ylabel('Oil TES multiplier (1× = 217 CNY/kWh$_{\\mathrm{th}}$)', fontsize=9.1)
        ax.set_title(ttl, fontsize=9.7, pad=5)

    axes[1].set_xlabel('Salt TES multiplier (1× = 100 CNY/kWh$_{\\mathrm{th}}$)', fontsize=9.5)

    fig.subplots_adjust(left=0.13, right=0.84, top=0.95, bottom=0.14, hspace=0.17)
    cax = fig.add_axes([0.87, 0.17, 0.032, 0.75])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Parity $T_{\\min}^*$ (°C)', fontsize=9.8)
    cb.ax.tick_params(labelsize=9.2)

    net_s = gaps[(gaps['metric'] == 'net') & (gaps['status'] == 'SALT_ALWAYS_CHEAPER')]
    net_o = gaps[(gaps['metric'] == 'net') & (gaps['status'] == 'OIL_ALWAYS_CHEAPER')]
    exp_s = gaps[(gaps['metric'] == 'export') & (gaps['status'] == 'SALT_ALWAYS_CHEAPER')]
    exp_o = gaps[(gaps['metric'] == 'export') & (gaps['status'] == 'OIL_ALWAYS_CHEAPER')]

    def _fmt_rng(s):
        if len(s) == 0:
            return 'n/a'
        lo, hi = float(s.min()), float(s.max())
        if abs(hi - lo) < 0.05:
            return f'{lo:+.1f}'
        return f'{lo:+.1f}..{hi:+.1f}'

    note = (
        f"Non-crossing LCOE gaps (Salt − Oil_best, CNY/MWh at 90 / 240 °C):\n"
        f"Net S ({len(net_s)}): {_fmt_rng(net_s.gap_90_CNY_MWh)} / {_fmt_rng(net_s.gap_240_CNY_MWh)}   |   "
        f"Net O ({len(net_o)}): {_fmt_rng(net_o.gap_90_CNY_MWh)} / {_fmt_rng(net_o.gap_240_CNY_MWh)}\n"
        f"Exp S ({len(exp_s)}): {_fmt_rng(exp_s.gap_90_CNY_MWh)} / {_fmt_rng(exp_s.gap_240_CNY_MWh)}   |   "
        f"Exp O ({len(exp_o)}): {_fmt_rng(exp_o.gap_90_CNY_MWh)} / {_fmt_rng(exp_o.gap_240_CNY_MWh)}"
    )
    fig.text(0.48, 0.015, note, ha='center', va='bottom', fontsize=7.5,
             bbox=dict(boxstyle='round,pad=0.3', fc='#F8F9F9', ec=C_LGRAY, lw=0.7))
    return fig


# ---------------------------------------------------------------------------
# Figure 11: 24-Yr Weather (2001-2024) & Cold-Tank-Following Trajectories
# ---------------------------------------------------------------------------
def build_figure_11() -> plt.Figure:
    wdf = pd.read_csv(P3_ENV / 't4_weather_24yr.csv')
    wsum = json.loads((P3_ENV / 't4_weather_summary.json').read_text(encoding='utf-8'))
    ecold = pd.read_csv(P3_ENV / 't4_extreme_cold_synthetic.csv')
    ct = pd.read_csv(P3_PLANT / 't2_cold_tank_follows_tmin.csv')
    curve = pd.read_csv(P3_CORE / 'allowable_cost_curve_d1.csv')
    t2w = pd.read_csv(P3_PLANT / 't2_table3_windows_and_hitecxl.csv')

    fig, axes = plt.subplots(2, 1, figsize=(PRINT_W_IN, 6.85), gridspec_kw={'height_ratios': [1.02, 1.08]})

    # (a) 24-yr NASA POWER vs Annual DNI + Extreme Cold T_amb -5/-10 K
    ax = axes[0]
    nasa = wdf[wdf['dataset'] == 'nasa_scaled'].copy()
    nasa['year_int'] = nasa['year'].astype(int)
    tmy = wdf[wdf['dataset'] == 'tmy_ref'].iloc[0]
    s_net = wsum['scaled_24yr_stats']['T_min_net_C']
    s_exp = wsum['scaled_24yr_stats']['T_min_export_C']

    n_valid_net = nasa[nasa['status_net'] == 'ROOT_FOUND']
    n_salt_net = nasa[nasa['status_net'] == 'SALT_ALWAYS_CHEAPER']
    n_valid_exp = nasa[nasa['status_export'] == 'ROOT_FOUND']
    n_salt_exp = nasa[nasa['status_export'] == 'SALT_ALWAYS_CHEAPER']
    r_dni = float(np.corrcoef(n_valid_net['annual_dni_used_kWh_m2'], n_valid_net['parity_T_min_net_C'])[0, 1])

    ax.axhspan(s_net['P10'], s_net['P90'], color=C_SALT, alpha=0.10,
               label=f"Net P10–P90 ({s_net['P10']:.1f}–{s_net['P90']:.1f} °C)")
    ax.axhspan(s_exp['P10'], s_exp['P90'], color=C_OIL, alpha=0.10,
               label=f"Exp P10–P90 ({s_exp['P10']:.1f}–{s_exp['P90']:.1f} °C)")
    ax.axhspan(240, 260, color='#EBF5FB', alpha=0.65, zorder=0)
    ax.axhline(240, color=C_GRAY, ls='--', lw=0.9)
    ax.axhline(s_net['P50'], color=C_SALT, ls=':', lw=1.1)
    ax.axhline(s_exp['P50'], color=C_OIL, ls=':', lw=1.1)

    ax.scatter(n_valid_net['annual_dni_used_kWh_m2'], n_valid_net['parity_T_min_net_C'],
               color=C_SALT, marker='o', s=32, edgecolor=C_DARK, lw=0.5,
               label=f'2001–2024 Net ({len(n_valid_net)}/24 roots, $r={r_dni:+.2f}$)')
    ax.scatter(n_valid_exp['annual_dni_used_kWh_m2'], n_valid_exp['parity_T_min_export_C'],
               color=C_OIL, marker='s', s=30, edgecolor=C_DARK, lw=0.5,
               label=f'2001–2024 Export ({len(n_valid_exp)}/24 roots)')

    # Censored SALT_ALWAYS_CHEAPER high-DNI years plotted above 240 C line
    ax.scatter(n_salt_net['annual_dni_used_kWh_m2'], np.full(len(n_salt_net), 246.0),
               color=C_SALT, marker='^', s=38, edgecolor=C_DARK, lw=0.6, zorder=5)
    ax.scatter(n_salt_exp['annual_dni_used_kWh_m2'], np.full(len(n_salt_exp), 253.0),
               color=C_OIL, marker='^', s=38, edgecolor=C_DARK, lw=0.6, zorder=5)
    ax.text(1655, 250.5, f'Salt cheaper throughout:\n{len(n_salt_net)} net, {len(n_salt_exp)} export yrs',
            ha='left', va='center', fontsize=6.8, color=C_SALT, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.14', fc='white', ec=C_SALT_L, lw=0.6, alpha=0.94))

    ax.scatter([tmy['annual_dni_used_kWh_m2']], [tmy['parity_T_min_net_C']],
               color='gold', marker='*', s=130, edgecolor=C_DARK, lw=0.8, zorder=6,
               label=f"Golmud TMY ({tmy['parity_T_min_net_C']:.1f} / {tmy['parity_T_min_export_C']:.1f} °C)")
    ax.scatter([tmy['annual_dni_used_kWh_m2']], [tmy['parity_T_min_export_C']],
               color='gold', marker='*', s=130, edgecolor=C_DARK, lw=0.8, zorder=6)

    m5_net = float(ecold[(ecold['case'] == 'TMY_minus_5K') & (ecold['c_P_CNY_kWth'] == 220.0) & (ecold['metric'] == 'net')]['parity_T_min_C'].iloc[0])
    m10_net = float(ecold[(ecold['case'] == 'TMY_minus_10K') & (ecold['c_P_CNY_kWth'] == 220.0) & (ecold['metric'] == 'net')]['parity_T_min_C'].iloc[0])
    ax.scatter([1898.2, 1898.2], [m5_net, m10_net], color=C_HITEC, marker='D', s=26,
               edgecolor=C_DARK, lw=0.6, zorder=5)
    ax.annotate(f'TMY −5/−10 K:\n{m5_net:.1f} / {m10_net:.1f} °C', xy=(1898.2, m10_net), xytext=(1940, m10_net - 32.0),
                ha='center', fontsize=7.2, color=C_HITEC, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_HITEC, lw=0.9))

    for yr, lbl_fmt, xy_t in [
        (2019, '2019 min DNI\n({})', (1655, 150.0)),
        (2012, '2012 coldest\n(5.8 °C; {})', (1770, 150.0)),
        (2023, '2023 (−21.2 °C)\n{}', (1655, 224.0)),
    ]:
        row = nasa[nasa['year_int'] == yr].iloc[0]
        raw_v = row['parity_T_min_net_C']
        if pd.isna(raw_v):
            ax.annotate(lbl_fmt.format('>240 °C (S)'), xy=(row['annual_dni_used_kWh_m2'], 246.0),
                        xytext=xy_t, fontsize=7.2, color=C_DARK,
                        arrowprops=dict(arrowstyle='->', color=C_GRAY, lw=0.8))
        else:
            val = float(raw_v)
            ax.annotate(lbl_fmt.format(f'{val:.1f} °C'), xy=(row['annual_dni_used_kWh_m2'], val),
                        xytext=xy_t, fontsize=7.2, color=C_DARK,
                        arrowprops=dict(arrowstyle='->', color=C_GRAY, lw=0.8))

    ax.set_xlim(1640, 2340)
    ax.set_ylim(142, 260)
    ax.set(xlabel='Annual DNI (kWh m$^{-2}$ a$^{-1}$, scaled to TMY mean)',
           ylabel='Parity $T_{\\min}^*$ (°C)',
           title='(a) 24-year NASA POWER & extreme cold ($c_P=220$)')
    ax.grid(True)
    ax.legend(loc='lower right', fontsize=6.8, ncol=1, frameon=True, framealpha=0.94)

    # (b) Cold-tank-following-T_min vs fixed-290 C LCOE_net (reconstructed cost basis)
    ax2 = axes[1]
    s540_env = curve[curve['tau_C'].isin([130, 150, 170, 190, 210, 238])].sort_values('tau_C')
    ax2.plot(s540_env['tau_C'], s540_env['salt_LCOE_net_CNY_MWh'], 'o--', color=C_SALT_L, lw=1.7, ms=4.2,
             label='540 °C Salt (fixed 290 °C cold tank)')
    all_b_vals = list(s540_env['salt_LCOE_net_CNY_MWh'].to_numpy())

    ct_d1 = ct[ct['scenario'] == 'd1_header'].copy()
    for fluid, col_key, lbl, col, ls, mk in [
        ('solar_salt', 'LCOE_net_flat', '540 °C Salt ($T_{\\mathrm{cold}}=T_{\\min}+52$ K, flat)', C_SALT, '-', 'o'),
        ('solar_salt', 'LCOE_net_split_dh', '540 °C Salt ($T_{\\mathrm{cold}}=T_{\\min}+52$ K, split-$\\Delta h$)', C_SALT, ':', '^'),
        ('hitec_xl', 'LCOE_net_flat', '500 °C Hitec XL ($T_{\\mathrm{cold}}=T_{\\min}+52$ K, flat)', C_HITEC, '-', 's'),
        ('hitec_xl', 'LCOE_net_split_dh', '500 °C Hitec XL ($T_{\\mathrm{cold}}=T_{\\min}+52$ K, split-$\\Delta h$)', C_HITEC, ':', 'D'),
    ]:
        sub = ct_d1[ct_d1['fluid'] == fluid]
        env = sub.groupby('tau_C')[col_key].min().reset_index().sort_values('tau_C')
        ax2.plot(env['tau_C'], env[col_key], linestyle=ls, marker=mk, color=col, lw=1.7, ms=4.2, label=lbl)
        all_b_vals.extend(env[col_key].to_numpy().tolist())

    hxl_170 = float(t2w[(t2w['row_type'] == 'table3_0_12h') & (t2w['scenario'] == 'd1_header') &
                        (t2w['window_label'] == '500_170_hitec_xl')]['LCOE_net_eval'].min())
    ax2.scatter([170.0], [hxl_170], color=C_PURP, marker='*', s=110, edgecolor=C_DARK, lw=0.7, zorder=6,
                label=f'500/170 °C Hitec XL (fixed 290 °C: {hxl_170:.1f})')
    oil_col = 'oil_d1_best_net' if 'oil_d1_best_net' in ct_d1.columns else 'oil_d1_cp280_best_net'
    oil_r2 = float(ct_d1[oil_col].iloc[0])
    all_b_vals.extend([hxl_170, oil_r2])
    ax2.axhline(oil_r2, color=C_OIL, ls='--', lw=1.7, label=f'Best VP-1 Oil (3 h: {oil_r2:.1f})')

    y_b_lo, y_b_hi = min(all_b_vals) - 18.0, max(all_b_vals) + 42.0
    ax2.axvspan(126, 188.0, color='#FDEBD0', alpha=0.45, zorder=0)
    ax2.axvline(188.0, color=C_OIL, ls='-.', lw=1.2)
    ax2.text(129.0, y_b_hi - 8.0, 'Optimistic upper bound ($T_{\\mathrm{cold}} < 240$ °C)\nviolates Rankine feedwater preheat',
             fontsize=7.3, color='#9C4000', fontweight='bold', va='top')

    ax2.set_xlim(126, 242)
    ax2.set_ylim(y_b_lo, y_b_hi)
    ax2.set(xlabel='Minimum operating temperature $T_{\\min}$ (°C)',
            ylabel='LCOE$_{\\mathrm{net}}$ (CNY/MWh)',
            title='(b) Cold-tank-following-$T_{\\min}$ ($T_{\\mathrm{cold}}=T_{\\min}+52$ K) vs fixed 290 °C')
    ax2.grid(True)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.48, -0.22), ncol=2,
               fontsize=6.7, frameon=True, framealpha=0.95)

    fig.subplots_adjust(left=0.11, right=0.98, top=0.95, bottom=0.14, hspace=0.34)
    return fig


# ---------------------------------------------------------------------------
# Figure 12: Ranked OAT Sensitivity Tornado (Top 16) & Joint Monte Carlo
# ---------------------------------------------------------------------------
def _oat_bound(status: str, val: float) -> tuple[float, bool]:
    s = str(status)
    if s == 'SALT_ALWAYS_CHEAPER':
        return 240.0, True
    if s == 'OIL_ALWAYS_CHEAPER':
        return 90.0, False
    return float(val), False


def _build_top16_factors() -> tuple[float, list[tuple[str, float, float, bool]]]:
    t1_five = pd.read_csv(P3_CORE / 't1_five_policies_parity.csv')
    t1_hdr = pd.read_csv(P3_CORE / 't1_header_sensitivity.csv')
    t1_grd = pd.read_csv(P3_CORE / 't1_guard_margin_sensitivity.csv')
    cg = pd.read_csv(P3_CORE / 'cost_grid_49x2_d1.csv')
    t3_sm = pd.read_csv(P3_PLANT / 't3_solar_multiple_sm20_25_30.csv', low_memory=False)
    t3_pb = pd.read_csv(P3_PLANT / 't3_powerblock_efficiency.csv', low_memory=False)
    t3_pmp = pd.read_csv(P3_PLANT / 't3_pumping_and_parasitics.csv', low_memory=False)
    t3_ind = pd.read_csv(P3_PLANT / 't3_indirect_tes_temperatures.csv', low_memory=False)
    sc = pd.read_csv(P3_ENV / 't4_econ_scans_d1.csv')
    wdf = pd.read_csv(P3_ENV / 't4_weather_24yr.csv')
    em = pd.read_csv(P3_ENV / 't4_emissivity_degradation.csv')

    ref_row = t1_five[(t1_five['basis'] == 'd1_header') & (t1_five['metric'] == 'net') & (t1_five['salt_policy'] == 'steady')].iloc[0]
    ref = float(ref_row['parity_T_min_C'])
    exp_row = t1_five[(t1_five['basis'] == 'd1_header') & (t1_five['metric'] == 'export') & (t1_five['salt_policy'] == 'steady')].iloc[0]
    setb_row = t1_five[(t1_five['basis'] == 'd1_header') & (t1_five['metric'] == 'net') & (t1_five['salt_policy'] == 'transient_inertia')].iloc[0]

    def _minmax(pairs: list[tuple[float, bool]]) -> tuple[float, float, bool]:
        vals = [p[0] for p in pairs]
        caps = [p[1] for p in pairs]
        hi_v = max(vals)
        cap_hi = any(c and abs(v - hi_v) < 1e-6 for v, c in pairs)
        return min(vals), hi_v, cap_hi

    factors: list[tuple[str, float, float, bool]] = []

    # 1. O&M differential
    om_sub = sc[(sc['scan_group'] == 'om_diff') & (sc['metric'] == 'net')]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in om_sub.iterrows()])
    factors.append(('O&M diff.\n(1.8/1.2 vs 1.2/1.8%)', lo, hi, cap))

    # 2. 24-yr weather
    nasa = wdf[wdf['dataset'] == 'nasa_scaled']
    w_pairs = [_oat_bound(r['status_net'], r['parity_T_min_net_C']) for _, r in nasa.iterrows()]
    lo, hi, cap = _minmax(w_pairs)
    factors.append(('24-yr weather\n(2001–2024 scaled)', lo, hi, cap))

    # 3. Emissivity scale (0.8 / 1.2)
    em_sub = em[(em['case_type'] == 'emissivity') & (em['c_P_CNY_kWth'] == 220.0) & (em['metric'] == 'net') & (em['eps_scale'].isin([0.8, 1.2]))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in em_sub.iterrows()])
    factors.append(('Emissivity scale\n(1.2 / 0.8)', lo, hi, cap))

    # 4. Solar multiple (2.0 / 3.0)
    sm_sub = t3_sm[(t3_sm['row_type'] == 'parity_summary') & (t3_sm['scenario'] == 'd1_header') & (t3_sm['c_P_CNY_kWth'] == 220.0) & (t3_sm['metric'] == 'net') & (t3_sm['SM'].isin([2.0, 3.0]))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in sm_sub.iterrows()])
    factors.append(('Solar multiple\n(SM 2.0 / 3.0)', lo, hi, cap))

    # 5. Salt TES cost (0.5x / 1.5x)
    s_cg = cg[(cg['metric'] == 'net') & (cg['oil_mult'] == 1.0) & (cg['salt_mult'].isin([0.5, 1.5]))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in s_cg.iterrows()])
    factors.append(('Salt TES cost\n(1.5× / 0.5×)', lo, hi, cap))

    # 6. Field CAPEX delta_F (+100 / -100)
    sc_num = pd.to_numeric(sc['param_value'], errors='coerce')
    df_sub = sc[(sc['scan_group'] == 'delta_F') & (sc['metric'] == 'net') & (sc_num.isin([-100.0, 100.0]))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in df_sub.iterrows()])
    factors.append(('Field CAPEX ΔF\n(+100 / −100)', lo, hi, cap))

    # 7. HX power cost (0 / 880)
    hx_sub = sc[(sc['scan_group'] == 'hx_c_P') & (sc['metric'] == 'net') & (sc_num.isin([0.0, 880.0]))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in hx_sub.iterrows()])
    factors.append(('HX power cost\n(0 / 880)', lo, hi, cap))

    # 8. PB efficiency
    pb_sub = t3_pb[(t3_pb['row_type'] == 'parity_summary') & (t3_pb['c_P_CNY_kWth'] == 220.0) & (t3_pb['metric'] == 'net') & (t3_pb['pb_case'].isin(['carnot_0.78', 'lit_pair_salt41.5_oil37.5']))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in pb_sub.iterrows()])
    factors.append(('PB eff. (41.5/37.5%\nvs $f_{\\mathrm{2nd}}=0.78$)', lo, hi, cap))

    # 9. Header loss (80 m heavy vs 0 m)
    hdr_sub = t1_hdr[(t1_hdr['strategy'] == 'steady') & (t1_hdr['metric'] == 'net') & (t1_hdr['header_length_m'].isin([0.0, 80.0]))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in hdr_sub.iterrows()])
    factors.append(('Header loss\n(80 m heavy vs 0 m)', lo, hi, cap))

    # 10. Oil TES cost (0.75x / 2.0x)
    o_cg = cg[(cg['metric'] == 'net') & (cg['salt_mult'] == 1.0) & (cg['oil_mult'].isin([0.75, 2.0]))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in o_cg.iterrows()])
    factors.append(('Oil TES cost\n(0.75× / 2.0×)', lo, hi, cap))

    # 11. Optical scale (0.95 / 1.05)
    opt_sub = em[(em['case_type'] == 'optical') & (em['c_P_CNY_kWth'] == 220.0) & (em['metric'] == 'net') & (em['optical_scale'].isin([0.95, 1.05]))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in opt_sub.iterrows()])
    factors.append(('Optical scale\n(0.95 / 1.05)', lo, hi, cap))

    # 12. LCOE convention
    lo, hi, cap = _minmax([_oat_bound(ref_row['status'], ref_row['parity_T_min_C']), _oat_bound(exp_row['status'], exp_row['parity_T_min_C'])])
    factors.append(('LCOE convention\n(net vs export)', lo, hi, cap))

    # 13. Maintenance policy
    lo, hi, cap = _minmax([_oat_bound(ref_row['status'], ref_row['parity_T_min_C']), _oat_bound(setb_row['status'], setb_row['parity_T_min_C'])])
    factors.append(('Maint. policy\n(steady vs setback)', lo, hi, cap))

    # 14. Pumping & aux
    pmp_sub = t3_pmp[(t3_pmp['row_type'] == 'parity_summary') & (t3_pmp['c_P_CNY_kWth'] == 220.0) & (t3_pmp['metric'] == 'net') & (t3_pmp['pair_label'].astype(str).str.startswith('diff_'))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in pmp_sub.iterrows()])
    factors.append(('Pumping & aux\n(±0.02 Darcy)', lo, hi, cap))

    # 15. Guard margin
    grd_sub = t1_grd[(t1_grd['metric'] == 'net') & (t1_grd['guard_K'].isin([5.0, 30.0]))]
    lo, hi, cap = _minmax([(float(r['parity_T_min_C']), False) for _, r in grd_sub.iterrows()])
    factors.append(('Guard margin $\\Delta T_g$\n(30 / 5 K)', lo, hi, cap))

    # 16. Indirect TES delta_T
    ind_sub = t3_ind[(t3_ind['row_type'] == 'parity_summary') & (t3_ind['scenario'] == 'd1_header') & (t3_ind['tes_cost_mode'] == 'component_built') & (t3_ind['c_P_CNY_kWth'] == 220.0) & (t3_ind['metric'] == 'net') & (t3_ind['tes_case'].isin(['375_305_15K', '383_297_7K']))]
    lo, hi, cap = _minmax([_oat_bound(r['status'], r['parity_T_min_C']) for _, r in ind_sub.iterrows()])
    factors.append(('Indirect TES $\\Delta T$\n(375/305 vs 383/297)', lo, hi, cap))

    # Evaluate the remaining Table S3 factors before ranking the leading 16.
    bop = pd.read_csv(P3_PLANT / 't3_100mw_plant_scale.csv')
    bop_sub = bop.query(
        'row_type == "plant_350mw_summary" and header_case == "d1_header" '
        'and metric == "net" and c_P_CNY_kWth == 220 and fixed_BOP_M_CNY in [0, 1050]'
    )
    tanks = pd.read_csv(P3_PLANT / 't3_tank_loss_scaling.csv')
    tank_sub = tanks.query('row_type == "parity_summary" and metric == "net" and c_P_CNY_kWth == 220')
    dispatch = pd.read_csv(P3_PLANT / 't3_dispatch_peak_first.csv')
    dispatch_sub = dispatch.query(
        'row_type == "parity_summary" and scenario == "d1_header" '
        'and metric == "net" and c_P_CNY_kWth == 220'
    )
    cold = pd.read_csv(P3_ENV / 't4_extreme_cold_synthetic.csv')
    cold_sub = cold.query('metric == "net" and c_P_CNY_kWth == 220')
    for label, sub in (
        ('Plant fixed BOP\n(1050 / 0 M CNY)', bop_sub),
        ('Tank-loss model\n(common / oil surface)', tank_sub),
        ('Dispatch priority\n(peak-first / non-valley)', dispatch_sub),
        ('Ambient temperature\n(TMY −10 K / TMY)', cold_sub),
    ):
        lo, hi, cap = _minmax([_oat_bound(row['status'], row['parity_T_min_C']) for _, row in sub.iterrows()])
        factors.append((label, lo, hi, cap))

    factors.sort(key=lambda item: item[2] - item[1], reverse=True)
    return ref, factors[:16]


def build_figure_12() -> plt.Figure:
    mc_json = json.loads((P3_ENV / 't4_monte_carlo_d1.json').read_text(encoding='utf-8'))
    mc_samples = np.load(P3_ENV / 't4_monte_carlo_joint_samples_d1.npz')

    ref, factors = _build_top16_factors()

    fig, axes = plt.subplots(2, 1, figsize=(PRINT_W_IN, 8.25), gridspec_kw={'height_ratios': [1.68, 1.0]})

    # (a) Tornado chart
    ax = axes[0]
    y_pos = np.arange(len(factors))[::-1]
    min_lo = min(f[1] for f in factors)
    max_hi = max(f[2] for f in factors)
    for y, (lbl, lo, hi, cap_hi) in zip(y_pos, factors):
        if lo < ref:
            ax.barh(y, ref - lo, left=lo, height=0.66, color=C_OIL, edgecolor=C_DARK, lw=0.55, alpha=0.88)
        if hi > ref:
            ax.barh(y, hi - ref, left=ref, height=0.66, color=C_SALT, edgecolor=C_DARK, lw=0.55, alpha=0.88)
        span = hi - lo
        span_txt = f'>{span:.0f} K' if cap_hi else f'{span:.1f} K'
        hi_txt = f'>240 ({span_txt})' if cap_hi else f'{hi:.1f} ({span_txt})'
        if hi > ref:
            ax.text(hi + 1.8, y, hi_txt, va='center', ha='left', fontsize=7.0, color=C_DARK)
        else:
            ax.text(ref + 1.8, y, span_txt, va='center', ha='left', fontsize=7.0, color=C_DARK)
        if lo < ref:
            ax.text(lo - 1.6, y, f'{lo:.1f}', va='center', ha='right', fontsize=7.0, color=C_DARK)

    ax.axvline(ref, color=C_DARK, lw=1.4, zorder=5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f[0] for f in factors], fontsize=6.4, linespacing=0.92)
    x_lo_a = min(105.0, min_lo - 28.0)
    x_hi_a = max(288.0, max_hi + 42.0)
    ax.set_xlim(x_lo_a, x_hi_a)
    ax.set(xlabel='Parity $T_{\\min}^*$ (°C)',
           title=f'(a) Top 16 drivers around ref. ($T_{{\\min}}^*={ref:.1f}$ °C)')
    ax.grid(True, axis='x')

    ax_top = ax.twiny()
    ax_top.set_xlim(x_lo_a + GUARD_K, x_hi_a + GUARD_K)
    ax_top.set_xlabel('Guard limit $T_g^* = T_{\\min}^* + 12$ K (°C)', fontsize=8.8)

    # (b) Joint Monte Carlo (N=10,000, correlated v2)
    ax2 = axes[1]
    bins = np.linspace(84, 248, 34)
    xs_grid = np.linspace(84, 248, 300)

    net_j = mc_json['joint_d1']['net']
    exp_j = mc_json['joint_d1']['export']
    max_dens = 0.0
    for metric, jstats, col, tag in [
        ('net', net_j, C_SALT, 'Net'),
        ('export', exp_j, C_OIL, 'Export'),
    ]:
        arr = mc_samples[metric]
        assert abs(np.percentile(arr, 50) - jstats['T_min_star_C']['P50']) < 1e-6
        lbl = f"Joint {tag} ({100.0 * jstats['frac_roots_found']:.1f}% roots)"
        ax2.hist(arr, bins=bins, density=True, color=col, alpha=0.25, edgecolor=col, lw=0.6)
        kde = gaussian_kde(arr)
        dens = kde(xs_grid)
        max_dens = max(max_dens, float(dens.max()))
        ax2.plot(xs_grid, dens, color=col, lw=2.0, label=lbl)
        st_t = jstats['T_min_star_C']
        ax2.axvline(st_t['P50'], color=col, ls='-', lw=1.4)
        ax2.axvline(st_t['P10'], color=col, ls=':', lw=1.0)
        ax2.axvline(st_t['P90'], color=col, ls=':', lw=1.0)

    n_st = net_j['T_min_star_C']
    e_st = exp_j['T_min_star_C']
    y_ann_n = max_dens * 0.56
    y_ann_e = max_dens * 0.50
    ax2.annotate(f"Net P50\n{n_st['P50']:.1f} °C\n({n_st['P10']:.1f}–{n_st['P90']:.1f})",
                 xy=(n_st['P50'], y_ann_n), xytext=(max(106.0, n_st['P50'] - 48.0), max_dens * 0.58), ha='center',
                 fontsize=7.3, fontweight='bold', color=C_SALT,
                 arrowprops=dict(arrowstyle='->', color=C_SALT, lw=0.9))
    ax2.annotate(f"Export P50\n{e_st['P50']:.1f} °C\n({e_st['P10']:.1f}–{e_st['P90']:.1f})",
                 xy=(e_st['P50'], y_ann_e), xytext=(min(229.0, e_st['P50'] + 20.0), max_dens * 0.45), ha='center',
                 fontsize=7.3, fontweight='bold', color=C_OIL,
                 bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none', alpha=0.96),
                 arrowprops=dict(arrowstyle='->', color=C_OIL, lw=0.9))

    N_tot = mc_json['N']
    top2 = sorted(net_j['spearman_corr_with_T_min_star'].items(), key=lambda kv: -abs(kv[1]))[:2]
    sp_lbl_map = {
        'om_oil': 'O&M$_o$', 'om_salt': 'O&M$_s$', 'weather_year_dni': 'DNI',
        'eps_scale': '$\\varepsilon$', 'delta_F': '$\\Delta F$',
    }
    sp_str = ', '.join(f"{sp_lbl_map.get(k, k)} {v:+.2f}" for k, v in top2)
    ax2.text(0.018, 0.96,
             f"No crossing at $T_g$ = 102–252 °C:\n"
             f"Net: {100*net_j['n_oil_always_cheaper']/N_tot:.2f}% O, {100*net_j['n_salt_always_cheaper']/N_tot:.1f}% S\n"
             f"Exp: {100*exp_j['n_oil_always_cheaper']/N_tot:.2f}% O, {100*exp_j['n_salt_always_cheaper']/N_tot:.1f}% S\n"
             f"Top ρ: {sp_str}",
             transform=ax2.transAxes, ha='left', va='top', fontsize=6.7,
             bbox=dict(boxstyle='round,pad=0.20', fc='#F8F9F9', ec=C_LGRAY, lw=0.7))

    ax2.set_xlim(84, 248)
    ax2.set_ylim(0, max(0.0172, max_dens * 1.32))
    ax2.set(xlabel='Parity $T_{\\min}^*$ (°C)', ylabel='Probability density',
            title='(b) Joint Monte Carlo ($N=10,000$: correlated 350 MW cost + guard + $\\varepsilon$ + 24-yr)')
    ax2.grid(True)
    ax2.legend(loc='upper right', fontsize=7.4, frameon=True, framealpha=0.94)

    fig.subplots_adjust(left=0.29, right=0.97, top=0.93, bottom=0.07, hspace=0.40)
    pos2 = ax2.get_position()
    ax2.set_position([0.13, pos2.y0, 0.84, pos2.height])
    return fig


def main():
    set_style()
    manifest_items = []
    builders = [
        ('Figure_1', build_figure_1),
        ('Figure_2', build_figure_2),
        ('Figure_3', build_figure_3),
        ('Figure_S1', build_figure_4),
        ('Figure_4', build_figure_5),
        ('Figure_5', build_figure_6),
        ('Figure_6', build_figure_7),
        ('Figure_7', build_figure_8),
        ('Figure_8', build_figure_9),
        ('Figure_9', build_figure_10),
        ('Figure_10', build_figure_11),
        ('Figure_11', build_figure_12),
    ]
    for name, fn in builders:
        fig = fn()
        _save_fig(fig, name, manifest_items)

    manifest = {
        'print_width_cm': 13.5,
        'print_width_in': PRINT_W_IN,
        'png_dpi': 200,
        'figures': manifest_items,
    }
    manifest_path = PNG_DIR / 'figure_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Wrote manifest: {manifest_path.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    main()
