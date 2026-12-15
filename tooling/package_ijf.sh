#!/bin/bash
# Builds the IJF submission folder. Run from the project root.
set -e
ROOT=/home/user/fl; OUT=$ROOT/submission_IJF; cd $ROOT/paper
for f in manuscript_IJF_anonymized; do pdflatex -interaction=nonstopmode $f >/dev/null; bibtex $f >/dev/null; pdflatex -interaction=nonstopmode $f >/dev/null; pdflatex -interaction=nonstopmode $f >/dev/null; done
pdflatex -interaction=nonstopmode title_page_IJF >/dev/null; pdflatex -interaction=nonstopmode title_page_IJF >/dev/null
pdflatex -interaction=nonstopmode cover_letter_IJF >/dev/null
for f in online_supplement_IJF; do pdflatex -interaction=nonstopmode $f >/dev/null; bibtex $f >/dev/null; pdflatex -interaction=nonstopmode $f >/dev/null; pdflatex -interaction=nonstopmode $f >/dev/null; done
cp manuscript_IJF_anonymized.pdf title_page_IJF.pdf cover_letter_IJF.pdf online_supplement_IJF.pdf $OUT/
# LaTeX source of the anonymized manuscript
rm -rf /tmp/ltxsrc && mkdir -p /tmp/ltxsrc/figs
cp manuscript_IJF_anonymized.tex manuscript_IJF_anonymized.bbl online_supplement_IJF.tex online_supplement_IJF.bbl ijf-apa.bst abstract.tex sec_*.tex par_*.tex tab_*.tex refs.bib /tmp/ltxsrc/
cp figs/fig1_design.pdf figs/fig2_arenaA_shapley.pdf figs/fig3_arenaB.pdf figs/fig4_arenaA_regimes.pdf figs/fig5_placebo.pdf figs/fig6_arenaC.pdf /tmp/ltxsrc/figs/
(cd /tmp/ltxsrc && rm -f $OUT/manuscript_IJF_anonymized_latex.zip && zip -qr $OUT/manuscript_IJF_anonymized_latex.zip .)
# highlights as .docx
python3 - <<'PY'
import docx
d = docx.Document(); d.add_heading('Highlights', level=1)
for l in open('/home/user/fl/submission_IJF/highlights_IJF.txt').read().strip().split('\n'): d.add_paragraph(l, style='List Bullet')
d.core_properties.author = ''; d.core_properties.last_modified_by = ''; d.save('/home/user/fl/submission_IJF/highlights_IJF.docx')
PY
# anonymized replication supplement
S=/tmp/supp/replication_package; rm -rf /tmp/supp && mkdir -p $S/results $S/lit $S/data/proc $S/paper/figs $S/code
cp $ROOT/code/*.py $ROOT/code/*.sh $S/code/
cp $ROOT/results/*.csv $ROOT/results/*.json $ROOT/results/numerical_changes.md $S/results/
for l in $ROOT/results/*.log; do grep -a "^done" $l > $S/results/$(basename $l) || true; done
cp $ROOT/lit/* $S/lit/
cp $ROOT/data/proc/provenance_sha256.json $S/data/proc/ 2>/dev/null || true
cp $ROOT/paper/tab_*.tex $S/paper/; cp $ROOT/paper/figs/fig[1-6]_*.pdf $S/paper/figs/
cp $ROOT/README_anonymized.md $S/README.md
find $S -name "__pycache__" -o -name ".git*" -o -name ".DS_Store" | xargs rm -rf
(cd /tmp/supp && rm -f $OUT/online_supplement_replication_IJF.zip && zip -qr -X $OUT/online_supplement_replication_IJF.zip replication_package)
ls -la $OUT
