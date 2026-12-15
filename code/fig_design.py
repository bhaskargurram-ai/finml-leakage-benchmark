import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
# Drawn at print width (6.5 in); the smallest text is 8 pt.
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42})
C = {'data': '#dbe9f9', 'pipe': '#eef3ea', 'leak': '#fde3d4', 'eval': '#efeafc', 'edge': '#4a4a4a'}
fig, ax = plt.subplots(figsize=(6.5, 5.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 82); ax.axis('off')
def box(x, y, w, h, text, fc, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=C['edge'], lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal', linespacing=1.3)
def arrow(x0, y0, x1, y1, color='#4a4a4a'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, color=color, lw=1.0))
ax.text(0.5, 80, '1. Data', fontsize=8.5, weight='bold')
box(1, 63, 23, 14.5, 'Arena A\nequity premium\n14 predictors, monthly\ntest 1957–2024', C['data'])
box(26, 63, 23, 14.5, 'Arena B\n49 industries, daily\n10 features\ntest 1991–2026', C['data'])
box(51, 63, 23, 14.5, 'Arena C\n6 daily return series\nVMD modes + LSTM\ntest 2000–2026', C['data'])
box(76, 63, 23, 14.5, 'Placebo world\ntarget or day order\npermuted\n(true skill = 0)', C['data'])
for x in (12.5, 37.5, 62.5, 87.5): arrow(x, 62.3, x, 58.2)
ax.text(0.5, 55.5, '2. Walk-forward pipeline (periodic refits; data, grids and seeds fixed)', fontsize=8.5, weight='bold')
stages = [('Feature\nconstruction', 'ALIGN · PUB\nHP · DECOMP'), ('Preprocessing\nscope', 'SCALE · FSEL\nENTITY'), ('Model\nselection', 'TUNE\nCVSHUF · SHUF'), ('Evaluation\nwindow', 'START')]
for i, (s, ch) in enumerate(stages):
    x = 1 + 25 * i
    box(x, 42, 23, 10.5, s, C['pipe'], bold=True); box(x, 27.5, 23, 9.5, ch, C['leak'])
    arrow(x + 11.5, 37.6, x + 11.5, 41.4, color='#c4501b')
    if i < 3: arrow(x + 23.5, 47.2, x + 25.5, 47.2)
ax.text(0.5, 23.3, 'Leakage channels (orange), each on or off: 2$^5$ = 32 configurations in Arenas A and B, 2$^4$ = 16 in Arena C', fontsize=8, color='#a8430f')
ax.text(0.5, 19.3, '3. Evaluation', fontsize=8.5, weight='bold')
box(1, 1, 30, 15.5, 'Metrics\n$R^2_{OS}$, Clark–West, SPA\nCER, net Sharpe, IC\nDSR, PBO', C['eval'])
box(35, 1, 30, 15.5, 'Attribution\nShapley values\nsolo vs. joint effects\nblock bootstrap', C['eval'])
box(69, 1, 30, 15.5, 'Output\ninflation by channel\nplacebo false discoveries\nPIT-WF reporting card', '#f3f3f3')
arrow(31.6, 8.7, 34.4, 8.7); arrow(65.6, 8.7, 68.4, 8.7)
plt.savefig('paper/figs/fig1_design.pdf', bbox_inches='tight'); plt.savefig('paper/figs/fig1_design.png', dpi=200, bbox_inches='tight')
