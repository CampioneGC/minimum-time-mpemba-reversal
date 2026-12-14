# Minimum time for a Mpemba reversal in a three-state Markov chain with bounded exit rates

**Cang Gu** · [Read the manuscript (PDF)](manuscript1.pdf)

How quickly can an initially hotter system overtake a cooler one in the same bath? This paper minimizes the first reversal time in the thermomajorization order over reversible three-state Markov chains with bounded exit rates. Every optimal chain connects both excited levels directly to the ground level.

## Reproduce Table 1 and Figure 1

Run these commands from the repository root with Python 3.9 or later.

```bash
python -m pip install -r requirements.txt
python anc/check_contact.py
python anc/optimal_time.py 1/5 3/10 4/5 --digits 10
```

The first script evolves the two distributions and checks their Lorenz curves. The second bounds the minimum time using rational arithmetic and the Python standard library.

| Choice of rates | q | First reversal time multiplied by Γ |
| --- | ---: | ---: |
| Zero hot slow mode | 0.724138 | 16.266544 |
| Fastest reversal | 0.637345 | 12.990717 |

For these Boltzmann factors, optimizing the rates shortens the time by **20.14%**. The second script returns an interval containing the optimum, so compare the printed values after rounding.

## Build the paper

The [LaTeX source](latex/main.tex) includes the TikZ figures and a prebuilt bibliography. Run pdfLaTeX twice from the source directory to resolve cross-references.

```bash
cd latex
pdflatex main.tex
pdflatex main.tex
```

## Citation

See [CITATION.cff](CITATION.cff) for citation details. The manuscript describes the use of generative AI before the references.
