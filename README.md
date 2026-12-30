# The best fidelity of entanglement embezzlement

Paper: [main.pdf](main.pdf)

Paper and programs.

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
