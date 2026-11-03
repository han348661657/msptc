"""Figure 1: system boundaries of the two plant configurations (drawn, no data)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42})
HOT, COLD, OIL, ELEC, EDGE = '#c0392b', '#2471a3', '#b9770e', '#6c3483', '#444444'

def box(ax, x, y, w, h, text, fc='white', ec=EDGE, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.12', fc=fc, ec=ec, lw=1.0))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs, linespacing=1.25)

def arrow(ax, pts, color, label=None, at=None, ha='center', va='bottom', fs=7):
    for p, q in zip(pts[:-1], pts[1:]):
        last = q == pts[-1]
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>' if last else '-', mutation_scale=9,
                                     color=color, lw=1.3, shrinkA=0, shrinkB=0))
    if label:
        ax.text(at[0], at[1], label, ha=ha, va=va, fontsize=fs, color=color)

fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0))
for ax in axes:
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.3); ax.set_aspect('equal'); ax.axis('off')

for k, ax in enumerate(axes):
    oil = k == 1
    ax.text(0.0, 4.15, '(b) Thermal oil field with indirect two-tank salt storage' if oil else
            '(a) Direct molten-salt field and storage (Solar Salt)', fontsize=9, weight='bold', va='top')
    box(ax, 0.1, 2.0, 2.6, 1.5, 'Solar field\n600 m loop, 5.77 m aperture\n' + ('oil 290 → 390 °C' if oil else 'salt 290 → 540 °C'))
    box(ax, 0.1, 0.15, 2.6, 1.15, 'Receiver maintenance\nT ≥ T$_{min}$ + 12 K\n' + ('electric' if oil else 'electric, or heat from TES'), ec=ELEC)
    box(ax, 7.3, 1.9, 2.6, 1.4, 'Power block\n0.74 × Carnot efficiency\n10% parasitic fraction')
    box(ax, 4.0, 0.15, 2.6, 0.9, 'Grid: hourly export /\nimport ledger', ec=ELEC)
    if not oil:
        box(ax, 4.0, 2.75, 2.0, 0.75, 'Hot tank 540 °C', fc='#fdedec', ec=HOT)
        box(ax, 4.0, 1.55, 2.0, 0.75, 'Cold tank 290 °C', fc='#ebf5fb', ec=COLD)
        arrow(ax, [(2.7, 3.15), (4.0, 3.15)], HOT, 'excess heat', (3.35, 3.2))
        arrow(ax, [(6.0, 3.12), (7.3, 3.0)], HOT, 'discharge', (6.65, 3.12))
        arrow(ax, [(2.7, 2.55), (3.5, 2.55), (3.5, 2.5), (7.3, 2.5)], HOT, 'direct supply', (6.65, 2.53))
        arrow(ax, [(7.3, 2.05), (6.0, 1.9)], COLD, 'return', (6.65, 1.65), va='bottom')
        arrow(ax, [(4.0, 1.85), (3.2, 1.85), (3.2, 2.2), (2.7, 2.2)], COLD, '290 °C header', (3.25, 1.6), va='bottom', ha='center')
    else:
        box(ax, 3.4, 2.75, 1.5, 0.75, 'Oil–salt HX\n15 K approach', ec=OIL, fs=7.5)
        box(ax, 5.3, 2.95, 1.6, 0.55, 'Hot salt 375 °C', fc='#fdedec', ec=HOT, fs=7.5)
        box(ax, 5.3, 2.2, 1.6, 0.55, 'Cold salt 305 °C', fc='#ebf5fb', ec=COLD, fs=7.5)
        arrow(ax, [(2.7, 3.15), (3.4, 3.15)], OIL)
        arrow(ax, [(4.9, 3.22), (5.3, 3.22)], HOT)
        arrow(ax, [(6.9, 3.22), (7.3, 3.0)], HOT, '360 °C oil', (7.35, 3.38), ha='left')
        arrow(ax, [(2.7, 2.4), (3.0, 2.4), (3.0, 1.75), (7.3, 1.95)], OIL, 'direct supply 390 °C', (5.2, 1.6), va='bottom')
        ax.text(4.15, 2.55, 'charge return 320 °C;\nunstored enthalpy dumped', fontsize=6.5, ha='center', va='top', color=OIL)
    arrow(ax, [(8.6, 1.9), (8.6, 0.6), (6.6, 0.6)], ELEC, 'E$_{gen}$', (8.7, 1.2), ha='left')
    arrow(ax, [(4.0, 0.6), (2.7, 0.6)], ELEC, 'E$_{imp}$', (3.35, 0.65))
    arrow(ax, [(1.4, 1.3), (1.4, 2.0)], ELEC, 'standby heat', (1.5, 1.55), ha='left')

fig.tight_layout(pad=0.2, h_pad=0.6)
out = Path(__file__).resolve().parents[1]
fig.savefig(out/'Figure_1.pdf'); fig.savefig(out/'analysis/Figure_1_preview.png', dpi=170)
print('ok')
