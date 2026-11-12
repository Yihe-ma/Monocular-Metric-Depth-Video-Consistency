# Stereo report assets

- [classical_stereo.tex](classical_stereo.tex) — methods, evaluation protocol, results, and limitations for the calibrated stereo experiment.
- [classical_stereo.bib](classical_stereo.bib) — bibliography entries used by the section.
- [figures](figures/) — committed qualitative and sensitivity figures.
- [prepare_figures.py](prepare_figures.py) — copies figures from a complete local run into this directory.
- [preview.tex](preview.tex) — standalone section preview.

From `Part1_1`, run `python report/prepare_figures.py` after evaluation, then include `\\input{report/classical_stereo.tex}` in a LaTeX document with the bibliography entries. Figure paths are relative to `Part1_1`. The preview is not a substitute for a complete integrated report.
