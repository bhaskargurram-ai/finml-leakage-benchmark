import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
C = {'data': '#dbe9f9', 'pipe': '#eef3ea', 'leak': '#fde3d4', 'eval': '#efeafc', 'edge': '#4a4a4a'}
fig, ax = plt.subplots(figsize=(10, 4.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis('off')
def box(x, y, w, h, text, fc, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=C['edge'], lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal', linespacing=1.25)
def arrow(x0, y0, x1, y1, style='-|>', color='#4a4a4a', ls='-'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10, color=color, lw=1.0, linestyle=ls))
# column 1: data
box(1, 30, 17, 12, 'Arena A\nGoyal–Welch–Zafirov\n14 predictors, monthly\n1931–2024', C['data'])
box(1, 15, 17, 12, 'Arena B\n49 FF industries\ndaily, 10 features\n1969–2026', C['data'])
box(1, 0.5, 17, 11, 'Placebo world\npermuted months/days\n(true skill = 0)', C['data'])
# column 2: pipeline stages
stages = [('Feature\nconstruction', 'ALIGN · PUB · HP'), ('Pre-processing\nscope', 'SCALE · FSEL\nENTITY'), ('Model\nselection', 'TUNE · CVSHUF'), ('Evaluation\nwindow', 'START')]
x = 23
for i, (s, ch) in enumerate(stages):
    box(x, 26, 13, 12, s, C['pipe'], bold=True)
    box(x, 13, 13, 8, ch, C['leak'], fs=8)
    arrow(x + 6.5, 21.6, x + 6.5, 25.4, color='#c4501b')
    if i < 3: arrow(x + 13.6, 32, x + 15.4, 32)
    x += 16
ax.text(23, 42.5, 'Walk-forward pipeline (refit yearly; data, grids, seeds fixed)', fontsize=9, weight='bold')
ax.text(23, 9.0, 'Leakage channels: each switched on/off  →  2$^5$ = 32 configurations per arena', fontsize=8.5, color='#c4501b')
for yy in [36, 21, 6.5]: arrow(18.6, yy, 22.4, 32 if yy == 36 else (30 if yy == 21 else 28), ls='-')
# column 3: evaluation
box(86.5, 29, 13, 13, 'Metrics\n$R^2_{OS}$, Clark–West\nCER, net Sharpe\nIC, DSR, PBO', C['eval'], fs=8)
box(86.5, 13, 13, 13, 'Attribution\nShapley values\nsolo vs. joint\n+ regime splits', C['eval'], fs=8)
arrow(85.6, 32, 86.4, 34); arrow(93, 28.4, 93, 26.6)
box(23, 0.5, 61, 6, 'Output: inflation by channel · placebo false discoveries · regime signatures\n→ PIT-WF protocol and reporting card', '#f6f6f6', fs=8)
arrow(93, 12.4, 84.6, 4.5)
plt.savefig('paper/figs/fig1_design.pdf', bbox_inches='tight'); plt.savefig('paper/figs/fig1_design.png', dpi=150, bbox_inches='tight')
