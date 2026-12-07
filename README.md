# Spanning forest polynomial identities

This project aims to find and verify quadratic identities between spanning forest polynomials of graphs, of the form

$$\Phi^P \thinspace \Phi^Q = \sum_{i,j} a_{ij} \thinspace \Phi^{P_i} \thinspace \Phi^{Q_j},$$

where

- $P$ and $Q$ are partitions of a set of marked vertices,
- $P_i$, $Q_j$ range over all partitions of those vertices into a fixed number of parts,
- and the coefficients $a_{i,j}$ are to be determined.

As seen below, for higher order identities some of the coefficients are free and there are infinite families of identities for the given partitions.

This is a Python port of the original numerical Mathematica code behind (Vlasev and Yeats, 2012[^vlasev2012]). This version also confirms identities symbolically.

## Background and conventions

For a graph $G$ and a partition $P$ of some of its vertices (the marked vertices), the spanning forest polynomial $\Phi_G^P$ sums over spanning forests with one tree per part of $P$, where each tree contains the marked vertices of its part.

- Monomials are the edges in the forest. This is the reverse of Brown and Yeats, who use the edges not in the forest. With one part, $\Phi$ is the Kirchhoff (tree) polynomial, and $\psi_G$ is its reciprocal.
- Partitions are written as patterns, one digit per marked vertex, numbering parts in order of first appearance. With marked vertices `[0, 1, 2, 3]`, the pattern `1213` means the partition $\lbrace 0, 2\rbrace, \lbrace 1\rbrace, \lbrace 3\rbrace$. Patterns are sorted, which fixes the numbering of the $a_{ij}$.
- Partition sizes: By default the $P_i$ terms have $|P| + 1$ parts and the $Q_j$ terms have $|Q| - 1$. With `balanced=True` they have $\lfloor N \rfloor$ and $\lceil N \rceil$ parts, respectively, where $N = (|P|+|Q|)/2$.

## How it works

1. Enumerate the spanning trees of the graph directly. The search algorithm never includes an edge that would close a cycle and never excludes one that would disconnect the graph, so every branch ends in a tree.
2. Get every spanning forest with $k$ trees by removing $k - 1$ edges from each tree. Group the forests by the partition they induce on the marked vertices.
3. Find the identities by evaluating every polynomial at random integer points exactly. Each point gives one linear equation in the $a_{ij}$. Using a few more points than unknowns, row reduction modulo primes gives the full solution family, except with negligible probability (see Limitations). Its rational coefficients are recovered with the Chinese remainder theorem and rational reconstruction, then checked exactly against the equations. `--exact-solver` (or `modular=False`) uses `sympy.linsolve` instead, which gives the same result much more slowly.
4. Optionally verify the identities by expanding every product symbolically and checking that the whole solution family satisfies the exact linear system. Squarefree monomials are stored as bitmasks, so the product of $a$ and $b$ is the key `(a | b, a & b)`. With NumPy (up to 40 edges), a monomial is instead the integer $\sum_e \text{exponent}_e \cdot 3^e$, so the key of a product is the sum of the keys.

## Usage

### Start

To start, install the required dependencies with `pipenv`, run `pytest` to verify the current test suite passes:

```bash
pipenv install --dev
pipenv run pytest
```

To see all CLI arguments, run:

```bash
pipenv run python main.py --help
```

---

### Finding identities with explicit partitions

For particular partitions run, for example:

```bash
pipenv run python main.py 1111 1234 --graph K6 --balanced --verify
```

- The positional arguments are the two partitions $P$ and $Q$ entered as patterns.
- `--graph` takes `K<n>` for the complete graph on $n$ vertices, or an explicit list of edges like `0-1,1-2,2-0`.
- `--marked` (optional, see below) takes a list of marked vertices (by index). By default this is the first $|P|$ vertices.
- `--balanced` (optional) balances the partitions on the RHS of the equation, as described above.
- `--verify` (optional) verifies a resulting solution symbolically.

The example here finds the general four-vertex identity for $K_6$ from the original paper.

Or in Python:

```python
from spanning_forests import Graph, IdentitySolver, complete_graph

solver = IdentitySolver(Graph(complete_graph(6)), marked=[0, 1, 2, 3])

solution = solver.solve_problem('1111', '1234', balanced=True, verify=True)
solution.coefficients  # maps (P_i, Q_j) pattern pairs to coefficients, with free parameters
solution.dimension     # 8
solution.verified      # True

print(solution.report())
print('\nFull identity:\n')
print(solution.identity())
```

- `.solve_problem()` returns a `Solution`, or `None` if there is no identity.
- `.report()` lists each coefficient as free, fixed (a nonzero constant), dependent (determined by the free ones) or forbidden (always 0), along with a count of each.
- `.identity()` writes out the identity in terms of the partitions.

Run it with:

```bash
pipenv run python -m examples.partitions
```

---

### Finding identities by specifying relations

For relations/shapes, run:

```bash
pipenv run python main.py --relations 2,2,3 --marked 0,1,2,3 --graph K6
```

to print the dimension of the space of linear relations between all products of forest polynomials with those shapes.

- `--relations` takes a shape for the number of parts of each factor. For example, `2,2,3` represents a product of three forest polynomials. Mixed shapes need the same number of factors and the same total number of parts.
- `--marked`: same as above.
- `--graph`: same as above.
- `--show-relations` (optional) also prints a basis of the relations, with coprime integer coefficients.
- `--new` (optional) splits the dimension into relations inherited from fewer factors, which are a relation with one factor fewer times any forest polynomial, and new ones.
- `--sweep N` (optional) prints these counts on complete graphs up to $K_N$, in place of `--graph`.
- `--verify` (optional) proves the family by expanding every product into monomials, as for $P$ and $Q$.

With `--relations` and `--product`, it expands a fixed product of any number of factors in the products with the given shapes, and prints the solution family and identity as for $P$ and $Q$. For example,

```bash
pipenv run python main.py --relations 3,3,3 --product 1111,1234,1234 --marked 0,1,2,3 --graph K6
```

writes a product of three forest polynomials in terms of three-part partitions.

Products are unordered here, so when two factors on the right have the same number of parts, the family is smaller than the one from $P$ and $Q$ by the swaps of those factors. Otherwise the two searches give the same family.

Or in Python:

```python
from spanning_forests import Graph, Marking, complete_graph

marking = Marking(Graph(complete_graph(6)), [0, 1, 2, 3])

marking.relation_counts([(2, 3)])  # RelationCounts(products=42, dimension=8, inherited=0, new=8)
marking.find_relations([(2, 3)])   # a basis of the relations, with coprime integer coefficients
solution = marking.expand_product(('1111', '1234', '1234'), [(3, 3, 3)], verify=True)

print(solution.report())
print('\nThe full identity:\n')
print(solution.identity())
```

- `.relation_counts()` determines how many of the resulting relations come as inherited from identities with fewer factors, and how many are brand new.
- `.find_relations()` finds abasis of the relations on the graph between all products with the given shapes.
- `.expand_product()` finds an explicit solution.
- `.report()` lists each coefficient as free, fixed (a nonzero constant), dependent (determined by the free ones) or forbidden (always 0), along with a count of each.
- `.identity()` writes out the identity in terms of the partitions.

Run it with:

```bash
pipenv run python -m examples.relations
```

## Documentation

Longer explanations of the trickier parts are in `docs/`:

- [Generating forest polynomials](docs/forest-polynomials.md): spanning trees, forests, and patterns.
- [The modular solver](docs/modular-solver.md): how linear systems are solved exactly, and what the result guarantees.
- [Relations between products](docs/relations.md): shapes, dimensions, inherited and new relations, and expanding a fixed product.
- [Verification by expansion](docs/verification.md): monomial keys, chunking, and exact arithmetic.

## Results so far

### Three marked vertices

The search finds a 3-dimensional family. One member is

$$\Psi \thinspace \Phi^{\lbrace 1\rbrace,\lbrace 2\rbrace,\lbrace 3\rbrace} = \Phi^{\lbrace 1\rbrace,\lbrace 2,3\rbrace} \Phi^{\lbrace 1,2\rbrace,\lbrace 3\rbrace} + \Phi^{\lbrace 1\rbrace,\lbrace 2,3\rbrace} \Phi^{\lbrace 1,3\rbrace,\lbrace 2\rbrace} + \Phi^{\lbrace 1,2\rbrace,\lbrace 3\rbrace} \Phi^{\lbrace 1,3\rbrace,\lbrace 2\rbrace}$$

It holds on every graph tested: $K_4$, $K_5$, the house graph and the triangular prism.

### Four marked vertices

For $P$ = `1111`, $Q$ = `1234` with `balanced=True`, there are 42 unknowns $a_{ij}$ (7 two-part $P_i$ terms, the paper's $B$'s, times 6 three-part $Q_j$ terms, the $A$'s). The solution is an **8-dimensional affine family**, matching the paper:

| Graph | Free | Dependent | Forbidden |
|---|---|---|---|
| $K_5$, $K_6$, $K_7$, $K_8$, prism | 8 | 16 | 18 |

One member (all free parameters set to 0) is in [tests/test_identities.py](tests/test_identities.py) as `FOUR_VERTEX_RHS`.

### Five, six and seven marked vertices

For $P = 1\ldots1$ and $Q = 12\ldots m$ with the default partition sizes (two-part $P_i$ terms and $(m-1)$-part $Q_j$ terms), the search finds:

| Marked vertices | Graph | Unknowns | Free | Dependent | Forbidden | Time | Time with `--exact-solver` |
|---|---|---|---|---|---|---|---|
| 5 | $K_7$ | 150 | 15 | 65 | 70 | 0.46 s | 65 s |
| 6 | $K_7$ | 465 | 24 | 216 | 225 | 1.8 s | 3.3 hours |
| 7 | $K_8$ | 1,323 | 35 | 637 | 651 | 63 s | not run |

These runs were numerical only, without symbolic verification.

### The general pattern

The numbers of free parameters for 3, 4, 5, 6 and 7 marked vertices are 3, 8, 15, 24 and 35, which is $m(m-2)$ for $m$ marked vertices. This has been proved for identities of this form, with two-part and $(m-1)$-part partitions on the right-hand side (Fraser and Yeats, 2023[^fraser2023], Theorem 3.4.1).

### Performance

Four-vertex search ($P$ = `1111`, $Q$ = `1234`) on $K_n$, on a Mac, with the default settings (NumPy, `chunk_edges=8`). Peak memory is cumulative across the phases.

| Graph | Spanning trees | Build | Search | Verify | Peak memory |
|---|---|---|---|---|---|
| $K_5$ | 125 | < 0.01 s | 0.02 s | 0.13 s | 85 MB |
| $K_6$ | 1,296 | 0.01 s | 0.03 s | 0.23 s | 90 MB |
| $K_7$ | 16,807 | 0.09 s | 0.17 s | 1.5 s | 152 MB |
| $K_8$ | 262,144 | 1.8 s | 3.2 s | 2.3 min | 3.7 GB |

Verification multiplies every pair of terms (3.6 billion on $K_8$). Its cost across versions:

| Version | $K_7$ verify | $K_7$ peak memory | $K_8$ verify | $K_8$ peak memory |
|---|---|---|---|---|
| Pure Python | 6.9 s | 1.1 GB | stopped at 16 GB | > 16 GB |
| Pure Python, chunked (`chunk_edges=6`) | 5.9 s | 201 MB | 19 min | 13.6 GB |
| NumPy, chunked (`chunk_edges=8`) | 1.5 s | 152 MB | 2.3 min | 3.7 GB |

Before chunking, verification held a sparse row for every distinct product monomial. Extrapolating from $K_6$ and $K_7$ (about 0.3–0.45 µs per term pair and 500 bytes per monomial), $K_8$ would have needed about 20 minutes and 75–80 GB. Chunking builds the equations for one group of monomials at a time, so the peak depends on the largest group. The NumPy version encodes monomials so that a product is a sum of keys, reduces each column of a group to distinct monomials before combining them, and keeps the rows sparse until duplicates are removed.

The search evaluates the polynomials at all random points at once, modulo a few primes, and recovers the exact values with the Chinese remainder theorem. Spanning trees and forests are stored as bitmasks of their edges, so all trees minus a choice of edges are computed at once with NumPy, and forest polynomials are cached. Together these took the $K_8$ search from 11.7 s to 3.2 s.

For comparison, the original version took about 8 s on the $K_6$ search and 40 s on $K_7$, with no separate verification.

## Limitations

### Code

- **Shape of the identities.** Only identities $\Phi^P \Phi^Q = \sum c_{ij} \Phi^{P_i} \Phi^{Q_j}$ are searched, where all the $P_i$ terms have the same number of parts, and so do all the $Q_j$ terms. The two choices of sizes are the default ($|P| + 1$ and $|Q| - 1$) and `balanced`. Other shapes, such as mixed sizes or products of three polynomials, are handled by `--product`.
- **At most 9 parts.** Patterns label parts with single digits, so partitions with more than 9 parts are rejected. This limits the number of parts, not the number of vertices.
- **Simple graphs.** Graphs are 0/1 adjacency matrices: undirected, without multiple edges, loops or edge weights. A disconnected graph has no spanning trees, so all its forest polynomials are empty.
- **The search is probabilistic.** The random points use a fixed seed, so results are reproducible. A bad choice of points could only make a solution family or a space of relations too large, and it needs more than `extra_points` (10) of the points to be dependent. With $N$ unknowns, products of degree $D$ and coordinates up to $2^{20}$, the Schwartz-Zippel lemma bounds that chance by $\left(\frac{e (N + 10) D}{11 \cdot 2^{20}}\right)^{11}$, which is below $10^{-14}$ for $N = 10{,}000$ and $D = 20$. Use `--verify` to prove a family symbolically.
- **NumPy paths have size limits.** Generating forests with NumPy needs at most 64 edges, and verification at most 40 ($K_9$ has 36). Larger graphs fall back to much slower pure Python. Verifying a `--product` has no such fallback, and needs (factors + 1) to the power of the number of edges to be at most $2^{64}$. It also stops with an error if a coefficient of an expanded product might not fit in 64 bits. Evaluation recovers values up to about $2^{990}$ from 32 primes, and raises an error beyond that.
- **Single process.** Everything runs in one process and in memory. With `--exact-solver`, `sympy.linsolve` is fine for tens of unknowns but slow for hundreds.

### In practice

The sizes involved grow combinatorially, both in the graph and in the number of marked vertices.

- **Spanning trees.** All spanning trees are enumerated, and $K_n$ has $n^{n-2}$: 262,144 for $K_8$, 4.8 million for $K_9$ and 100 million for $K_{10}$. Forests are generated from the trees, so $K_9$ is roughly the largest complete graph within reach, while sparser graphs with more vertices can go further.
- **Verification.** It multiplies every pair of terms. For four marked vertices on $K_n$ that is about $26.7 \thinspace n^{2n-7}$ pairs: 22 million for $K_7$, 3.6 billion for $K_8$ and about 840 billion for $K_9$. At the $K_8$ rate, verifying on $K_9$ would take on the order of 9 hours.
- **Unknowns.** For $m$ marked vertices, the number of partitions into $k$ parts is the Stirling number $S(m, k)$, and there is one unknown per pair $(P_i, Q_j)$. For $P = 1\ldots1$ and $Q = 12\ldots m$ with the default partition sizes, that is 9 unknowns for 3 vertices, 42 for 4, 150 for 5, 465 for 6 and 1,323 for 7. With `balanced`, it is the same for 3 and 4, and then 625 for 5, 5,850 for 6 and 122,500 for 7. The search needs one random point per unknown. Row reduction modulo primes is dense, with memory quadratic and time cubic in the number of unknowns, so hundreds of thousands of unknowns are out of reach.

## Project layout

- `main.py`: runs the command line interface.
- `spanning_forests/`: the package. Everything meant to be used from Python can be imported from it directly.
  - `graph.py`: the `Graph` class, with its spanning trees, tree and graph polynomials, and spanning forest polynomials.
  - `identities.py`: the `IdentitySolver`, which searches for identities numerically and verifies them symbolically.
  - `relations.py`: the `Marking` class, with the dimension of the space of linear relations between products of forest polynomials with fixed numbers of parts, and the expansion of a fixed product in such products, inspired by the spaces of spanning forest identities in (Choi and Yeats, 2026[^choi2026]).
  - `solution.py`: the `Solution` class for a family of identities between products, with its report.
  - `polynomial.py`: `MultilinearPolynomial`, which stores each monomial as a bitmask of its edges and is used for all spanning forest polynomials, and a general `Polynomial` class for display.
  - `aliases.py`: type aliases shared by the modules.
  - `cli.py`: the command line interface.
  - `linear/`: building and solving linear systems.
    - `evaluation.py`: the linear system from exact evaluations at random points, modulo a few primes, with the Chinese remainder theorem.
    - `equations.py`: the exact linear system from expanding every product, in chunks, with NumPy or pure Python.
    - `modular.py`: solves linear systems by row reduction modulo primes, recovering the exact rational solution.
- `docs/`: longer explanations of the trickier parts.
- `tests/`: checks against brute-force forest enumeration, known identities, and the matrix-tree theorem.
- `examples/`: the Python code examples from this readme.

## References

[^vlasev2012]: Vlasev, A., & Yeats, K. (2012). A four-vertex, quadratic, spanning forest polynomial identity. *Electronic Journal of Linear Algebra*, 23(1), 923-941.
  [arXiv:1106.2869](https://arxiv.org/abs/1106.2869), [DOI:10.13001/1081-3810.1566](https://doi.org/10.13001/1081-3810.1566)

[^fraser2023]: Fraser, M., & Yeats, K. (2023). Column expansion identities and quadratic spanning forest identities. *Australasian Journal of Combinatorics*, 86, 271-307.
  [arXiv:2109.13401](https://arxiv.org/abs/2109.13401), [AJC 86](https://ajc.maths.uq.edu.au/v86.p271)

[^choi2026]: Choi, K., & Yeats, R. (2026). A framework for spanning forest identities. *arXiv preprint*.
  [arXiv:2610.14421](https://arxiv.org/abs/2610.14421)
