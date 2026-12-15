"""Set the widest tables in landscape so that the font stays legible. Run after fit_tables.py."""
import sys
for p in sys.argv[1:]:
    s = open(p).read()
    if 'sidewaystable' in s: continue
    s = s.replace(r'\begin{table}[t]', r'\begin{sidewaystable}').replace(r'\end{table}', r'\end{sidewaystable}').replace(r'max width=\textwidth', r'max width=\textheight')
    open(p, 'w').write(s)
