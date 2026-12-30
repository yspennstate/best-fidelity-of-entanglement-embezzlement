# The best fidelity of entanglement embezzlement

Paper: [main.pdf](main.pdf)

Paper and programs.

## Prior work

The exact equation for the best fidelity at n = m^K with its next term, the sharp rate, a universal family for all targets with the matching lower bound, and the sharp constant for regular families are due to Yian Wang, Shared entanglement in quantum networks, Zenodo, 21 December 2026, https://doi.org/10.5281/zenodo.25471464 (Theorems 120 to 122). The paper here adds a nested family of order 1/ln^2 n (a sharper statement is in the paper Classical communication does not help embezzlement), a lower bound through the capacity of entanglement, and readings of the problem as a numerical radius and as a qubit circuit.

- main.tex, main.pdf: the paper.
- exact.py: the optimal fidelity from the full matrix, from the level chain and from the equation.
- universal.py: exact overlaps for the single window catalyst.
- huge.py: the same for catalysts of rank up to 2^400, with a block-compressed spectrum.
- regular.py: the regular families (rank up to 2^400), figure figs/regular.pdf; regular.out is its output.
- nonflat.py, nonflat_big.py: optimised catalysts for targets that are not maximally entangled.
- tree.py: 1 - F*(n, m) for every n from the weighted tree of the remark on general n.
- nested.py, nested.out: the error of the nested sequence of the van der Corput proposition.
- figures.py, figs/: the figures (python figures.py [name ...]).

The programs need Python with numpy, scipy and matplotlib.
