# Pure $O$-Sequences for Rank-Five Matroids, Graphic Matroids of Rank at Most Eight, and Spanning-Tree Obstructions

Peiwei Wu and Qian Peng · December 11, 2026  
Corresponding author: Qian Peng, `qianpeng@student.unimelb.edu.au`

[Read the manuscript](main.pdf) · [LaTeX source](main.tex) · [Exact verifier](verify.py)

## Main results

1. **Simultaneous rank-five characterization.** A basis of an arbitrary finite rank-five matroid carries an Oh fibre system if and only if no three nonbasis elements form the single marked eight-element binary restriction $R_8$ (which contains an $F_7^*$ minor). Consequently every rank-five matroid without an $F_7^*$ minor—and in particular every rank-five matroid representable over any field of characteristic different from two, with loops and arbitrary parallel multiplicities—satisfies Stanley's pure $O$-sequence conjecture (conditional on Oh's Theorem 4.10 and, for the non-representable short-support case, completeness of the Mayhew–Royle nine-element catalogue). An independent $\mathbb{F}_3$-matrix calculation verifies all rank-five ternary matroids without using the catalogue.
2. **Graphic matroids of rank at most eight and an unbounded-rank class.** Every finite graphic matroid of rank at most eight, with arbitrary edge multiplicities, has an Oh-good basis. The proof also establishes an unbounded-rank Oh-good class consisting of all graphs dominated by a path on at most three vertices, with arbitrary parallel replication and exterior edge subdivision.
3. **All-tree obstructions for graphic and regular matroids.** The Heawood graph $H$ has exactly $84$ Oh-good spanning trees out of $50{,}421$ (one automorphism orbit), and doubling every edge leaves zero Oh-good spanning trees. Subdividing each edge of $2H$ once yields a $56$-vertex, $84$-edge simple biconnected graph $X$ with zero Oh-good spanning trees across all lifts of all $166$ projected core-tree orbits.
4. **Dense binary rank-six matroids.** Via a nested colex parallel-extension lift independent of Oh fibre systems, every matroid whose simplification is obtained from $\mathrm{PG}(5,2)$ by deleting either any subset of a hyperplane ($\le 31$ points, including $\mathrm{AG}(5,2)$ and $\mathrm{PG}(5,2)$) or at most nine arbitrary points satisfies Stanley's conjecture, with arbitrary parallel multiplicities and loops.
5. **Sums and series extensions.** We prove a sharp degree-and-slice purity criterion for pointed two-sums, prove that uniform series extension preserves pure realizability in every rank, and exhibit two proper binary three-sums of the same pointed summands with distinct $h$-vectors $(1,4,8,12,7)$ and $(1,4,8,12,8)$.

Companion preprint on rank-five binary and rank-six graphic matroids: [10.5281/zenodo.25064759](https://doi.org/10.5281/zenodo.25064759).

## Reproducing the verification

From the repository root, run with Python 3.9 or later (standard library only, zero `assert` statements):

```sh
python3 -I -B verify.py
python3 -O verify.py
```

Both invocations produce byte-identical output and pass all sections (`rank5`, `ternary`, `heawood`, `graphic`, `bench`, `simple`, `dense`, `sums`). Individual sections can be run with `--section <name>`, and the embedded filtered Mayhew–Royle projection can optionally be cross-checked against the public ranklines dataset (`10.5281/zenodo.6825419`) via `--ranklines <path>`.

## Building and citing

```sh
tectonic -X compile main.tex
```

Citation metadata is provided in [CITATION.cff](CITATION.cff), archive metadata in [.zenodo.json](.zenodo.json), and licensing in [LICENSE](LICENSE) (MIT).
