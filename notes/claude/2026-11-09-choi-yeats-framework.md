# Notes on Choi and Yeats, "A framework for spanning forest identities"

arXiv:2610.14421v1 (October 2026), by Kai Choi and Rowan Yeats. A working note on how the paper relates to this project. It is separate from the README for now.

## What the paper does

- **Same objects as here.** Marked vertices $[m]$ in a graph, set partitions of them, and spanning forest polynomials with monomials being the edges in the forest. Their minimal block numbering (Definition 4.12) is our pattern numbering.
- **Marking is not different.** The partial set partitions, such as $(1, -, 2, -)$, are shorthand for the sum over all full partitions extending them. Every identity can be rewritten with full partitions only, and the paper does this before counting dimensions.
- **Homogeneous spaces.** For a multiset $M$ of part counts, $X_{m,M}$ is the space of linear relations among products of partitions with those part counts, with no fixed left-hand side. Products are in a polynomial ring, so they are unordered. Two-factor cases are written $X_{m,k,\ell}$.
- **Dependence on the graph.** $X^{(n)}_{m,M}$ is the same space on $K_n$. Proposition 2.8 shows it can only shrink as $n$ grows, for any multiset $M$ and so for any number of factors. Identities on $K_n$ also hold on all its subgraphs, so complete graphs are the only ones that need checking. $K_m$ alone is not always large enough (Example 2.11).
- **Determinants.** The MTT map $\tau$ turns minors of the Laplacian into signed sums of partitions, and Muir's law extends homogeneous determinantal identities to all larger graphs. If all identities on $K_n$ come from determinants ("full enough"), then $K_n$ is generic. The authors check this for some cases with $m \leq 5$.
- **Linear MTT maps.** The ranks of the degree 1 maps are the Narayana numbers (Section 4). This has no direct use here yet.

## Recomputing Table 1

For each $(m, n, k, \ell)$: evaluate every forest polynomial at (unknowns + 10) random integer points, reduce modulo $2^{31} - 1$, build one row per point with one column per unordered product, and take unknowns minus rank. This is numerical evidence and not a proof. Errors could only make a dimension too high.

All 34 entries of Table 1 match. The other 29 entries below are not in the paper: $m = 4$ on $K_5$ and $K_6$, $m = 5$ on $K_7$ and $K_8$, $m = 6$ on $K_8$, and the blank $(k, \ell) = (2, 3)$ entry for $m = 6$ on $K_7$.

Our forest polynomials also reproduce Example 2.11 exactly, on $K_5$ and $K_6$.

| $m = 4$ | $K_4$ | $K_5$ | $K_6$ |
|---|---|---|---|
| (2, 2) | 0 | 0 | 0 |
| (2, 3) | 8 | 8 | 8 |
| (3, 3) | 0 | 0 | 0 |

| $m = 5$ | $K_5$ | $K_6$ | $K_7$ | $K_8$ |
|---|---|---|---|---|
| (2, 2) | 0 | 0 | 0 | 0 |
| (2, 3) | 68 | 64 | 64 | 64 |
| (2, 4) | 15 | 15 | 15 | 15 |
| (3, 3) | 20 | 20 | 20 | 20 |
| (3, 4) | 80 | 64 | 64 | 64 |
| (4, 4) | 0 | 0 | 0 | 0 |

| $m = 6$ | $K_6$ | $K_7$ | $K_8$ |
|---|---|---|---|
| (2, 2) | 0 | 0 | 0 |
| (2, 3) | 280 | 280 | 280 |
| (2, 4) | 180 | 175 | 175 |
| (2, 5) | 24 | 24 | 24 |
| (3, 3) | 210 | 210 | 210 |
| (3, 4) | 2052 | 1123 | 1123 |
| (3, 5) | 295 | 175 | 175 |
| (4, 4) | 340 | 210 | 210 |
| (4, 5) | 390 | 280 | 280 |
| (5, 5) | 0 | 0 | 0 |

For $m = 5$ the values do not change from $K_6$ to $K_8$, which agrees with the paper's computation that $K_6$ is generic for $(5, 2, 3)$ and $(5, 3, 4)$. For $m = 6$ nothing changes from $K_7$ to $K_8$ in any of the 10 cases. Since the spaces are nested, equal dimensions mean equal spaces, so $K_7$ and $K_8$ agree. That suggests $K_7$ is generic for $m = 6$, but does not prove it, since $K_9$ and beyond were not checked.

## What this settles for this project

**The old 320 was right.** The old run of `11111` x `12345` with `balanced` on $K_6$ used ordered pairs of three-part partitions. Its 320 free parameters are $\binom{25}{2} = 300$ from swapping $A \cdot B$ and $B \cdot A$, plus the 20 relations of $X_{5,3,3}$ in the table above.

**The `balanced` mode is an open case.** Part counts summing to $m + 1$ are the ones the paper says are motivated by quantum field theory, and only $(2, m-1)$ is known in general. The default mode here is exactly that known case, and `balanced` is a different one for $m \geq 5$.

**Convention at $m = 3$.** With ordered pairs, as in this code and in Fraser and Yeats, $m = 3$ gives 3. All three come from swaps. With unordered products the space is 0, which is why the paper states the theorem for $m \geq 4$.

## An observation not in the paper

Wherever the values have stopped changing, the table is symmetric under $(k, \ell) \mapsto (m + 1 - \ell, m + 1 - k)$. For example, for $m = 6$: (2, 3) and (4, 5) are both 280, (2, 4) and (3, 5) are both 175, (3, 3) and (4, 4) are both 210, and (2, 2) and (5, 5) are both 0. For $m = 5$: (2, 3) and (3, 4) are both 64, and (2, 2) and (4, 4) are both 0. The cases $(2, m-1)$ and $(3, 4)$ at $m = 6$ map to themselves.

It holds in all cases on $K_{m+1}$ for $m = 4, 5, 6$, and fails on $K_m$ (68 against 80, and 280 against 390). This is only a pattern in the numbers so far. The map sends a total part count $k + \ell$ to $2m + 2 - (k + \ell)$, so the cases with total $m + 1$ are exactly the ones that map to themselves.

## How it fits with higher-order identities

The multiset $M$ is the right general setting. Fix $m$ and a list of shapes, and find the space of relations among the products on $K_n$.

- **Mixed shapes.** $X_m$ is not graded, and Dodgson mixes $\lbrace 1, 3 \rbrace$ with $\lbrace 2, 2 \rbrace$. Products in one identity need the same number of factors and the same total part count for the degrees to match on every $n$.
- **Inherited identities.** A relation of lower degree times any $\Phi(C)$ is a relation of higher degree. To find truly new identities, report both the raw dimension and the part not generated from lower degree.
- **Common factors.** A term shared by every product cancels. For $\Phi^{12345} \Phi^{12345} \Phi^{11111}$, shape $\lbrace 1, 5, 5 \rbrace$, the shapes $\lbrace 2, 4, 5 \rbrace$ and $\lbrace 3, 3, 5 \rbrace$ all contain $\Phi^{12345}$, so only $\lbrace 3, 4, 4 \rbrace$ can give something truly cubic.
- **Proofs.** Sampling gives dimensions on each $K_n$. Proving an identity for all graphs needs the MTT map and Muir's law, which hold for any degree. That would be a separate, optional stage.

## Agreed plan

The goal is a survey of truly cubic and higher identities, with no physics constraint on the shapes. Start with every shape at degree 3 for $m = 4$ and $5$, then degree 4 at $m = 4$, and let the size limits set where it stops.

1. A space of relations for two factors with a dimension-only solve, tested against Table 1.
2. Any number of factors and mixed shapes.
3. Explicit identities, using `solve_modular` with a zero constant column.
4. The part not generated from lower degree, and a sweep over $n$.
5. The fixed left-hand side search through this code, keeping today's `solve_problem` until the results agree.
