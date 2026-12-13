import sys, re, glob
for p in sys.argv[1:]:
    s = open(p).read()
    if 'adjustbox' in s: continue
    s = re.sub(r'(\\begin\{tabular\})', r'\\begin{adjustbox}{max width=\\textwidth}\n\1', s)
    s = s.replace(r'\end{tabular}', '\\end{tabular}\n\\end{adjustbox}')
    open(p, 'w').write(s)
