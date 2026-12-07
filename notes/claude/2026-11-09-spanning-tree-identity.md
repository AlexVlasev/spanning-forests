# A spanning tree formula for products of forest polynomials

A working note on the first cubic results and a possible proof of the formula they suggest. Nothing here is in the README. Everything below is numerical evidence or a proof sketch, and has not been checked by a person yet.

## Notation

Fix $m$ marked vertices. $\Psi = \Phi^{1 \ldots 1}$ is the one-part polynomial, $\Phi^{12 \ldots m}$ is the $m$-part polynomial, and $\Phi^{(ij)}$ is the polynomial of the $(m-1)$-part partition that joins $i$ and $j$ and leaves every other marked vertex alone. A shape is the multiset of part counts of a product.

## The formula

For $m$ marked vertices, on every graph:

$$\Psi \thinspace (\Phi^{12 \ldots m})^{m-2} = \sum_{T} \prod_{ij \in T} \Phi^{(ij)}$$

where $T$ runs over the $m^{m-2}$ spanning trees of the complete graph on the marked vertices. At $m = 3$ this is the three-vertex identity in the README. At $m = 4$ it is the $\phi^2 \psi$ identity:

$$\Psi \thinspace (\Phi^{1234})^2 = \sum_{T} \prod_{ij \in T} \Phi^{(ij)}$$

with 16 terms of coefficient 1. These are the 16 triples of three-part partitions that form a spanning tree of $K_4$, and the 4 missing triples are the triangles.

## Evidence

- **Found by search.** `python main.py --relations 1,4,4 3,3,3 --marked 0,1,2,3 --graph K6 --show-relations` finds exactly one relation, with these 17 terms. There are no relations among the 56 products of shape $\lbrace 3, 3, 3 \rbrace$ alone, so the expansion is unique. The output is identical on $K_5$ through $K_8$, and the relation is checked by full expansion into monomials on $K_5$ in `tests/test_relations.py`.
- **The general formula.** Both sides were evaluated exactly at 3 random integer points on each of these graphs, and agreed every time:

| $m$ | Spanning trees | Graphs |
|---|---|---|
| 3 | 3 | $K_3$ to $K_6$ |
| 4 | 16 | $K_4$ to $K_8$ |
| 5 | 125 | $K_5$ to $K_8$ |
| 6 | 1,296 | $K_6$ to $K_8$ |

## Direction for a proof

It is enough to prove the formula on $K_n$, with independent edge variables, because setting edge variables to 0 gives any graph with $n$ vertices. Write $L$ for the Laplacian with $L_{ii} = \sum_k x_{ik}$ and $L_{ij} = -x_{ij}$. Section 1.1 of Choi and Yeats defines the opposite overall sign, but their Theorem 3.6 and Appendix A need this one. Split the vertices into the marked set $M$ and the unmarked set $U$, and let $H = L_{MM} - L_{MU} L_{UU}^{-1} L_{UM}$ be the Schur complement.

1. **$H$ is a weighted Laplacian on $K_m$.** It is symmetric with zero row sums, so $H$ is the Laplacian of the complete graph on $M$ with weights $y_{ij} = -H_{ij}$, which are rational functions. This is Lemma A.1 of Choi and Yeats, up to the sign convention.
2. **The denominator.** By the all-minors matrix-tree theorem, $\det L_{UU} = \Phi^{12 \ldots m}$, which counts the forests with one marked vertex per tree.
3. **The weights.** The same theorem applied to the minor with rows $M \setminus i$ and columns $M \setminus j$ removed, with equation (A.1) of Choi and Yeats, gives $y_{ij} = \Phi^{(ij)} / \Phi^{12 \ldots m}$. The sign of that minor is computed as $-1$ in their Appendix A, which matches $L_{ij} = -x_{ij}$. As a check, for $m = n$ this is $y_{ij} = x_{ij}$. For $m = 2$, $n = 3$, with $a = x_{12}$, $b = x_{13}$, $c = x_{23}$, it is $a + bc/(b+c) = (ab + ac + bc)/(b+c)$, as it should be.
4. **The tree polynomial.** For a marked vertex $r$, the same Schur complement applied to $L$ with row and column $r$ removed gives $\Psi = \det L(r \mid r) = \det L_{UU} \cdot \det H(r \mid r)$.
5. **Matrix-tree on $H$.** The matrix-tree theorem is a polynomial identity in the weights, so it applies to $y_{ij}$, and $\det H(r \mid r) = \sum_T \prod_{ij \in T} y_{ij}$.

Combining these, and using that each tree has $m - 1$ edges:

$$\Psi = \Phi^{12 \ldots m} \sum_T \prod_{ij \in T} \frac{\Phi^{(ij)}}{\Phi^{12 \ldots m}} = (\Phi^{12 \ldots m})^{2-m} \sum_T \prod_{ij \in T} \Phi^{(ij)}$$

Multiplying by $(\Phi^{12 \ldots m})^{m-2}$ gives the formula.

## The formula as a corollary of Choi and Yeats

The paper does not state the formula, but it follows from their Theorems 3.1 and 3.6 by the same argument as their Example 3.9. Worked out by hand, and not yet written up formally. Let $A_{ij}$ be the $(m-1)$-part partition joining $i$ and $j$, write $M = [m]$, and take

$$R = \delta(1 \mid 1) \thinspace \delta(M \mid M)^{m-2} - (-1)^{m-1} \sum_T \prod_{ij \in T} \delta(M \setminus i \mid M \setminus j)$$

1. **$R$ is homogeneous.** The sizes agree: $1 + m(m-2) = (m-1)^2$.
2. **The MTT map gives the formula.** $\tau_m$ sends $\delta(1 \mid 1)$ to $(1, \ldots, 1)$, $\delta(M \mid M)$ to $(1, 2, \ldots, m)$, and $\delta(M \setminus i \mid M \setminus j)$ to $-A_{ij}$, with the sign from their Appendix A. So $\tau_m(R)$ is exactly the spanning tree formula.
3. **It holds on $K_m$.** There $\Phi^{12 \ldots m} = 1$ and $\Phi^{(ij)} = x_{ij}$, so the formula is the matrix-tree theorem, and $\psi_m(R) = 0$ by Theorem 3.6.
4. **It extends to every graph.** Theorem 3.1 gives $R$ on every $K_n$. Remark 3.8 turns that into the formula on every $K_n$, and setting edge variables to 0 gives every graph.

**How well known this might be.** The ingredients are standard. Eliminating the unmarked vertices is Kron reduction, or the star-mesh transformation, of an electrical network, and $m = 3$ is the classical Dodgson case. The literature has not been searched for this exact statement.

## Related cubic results

Each row is on $K_5$ through $K_8$. "Relations" counts the relations among the right-hand products alone, and the left-hand product is in their span in every case.

| Product | Shape | Right-hand shape | Products | Relations |
|---|---|---|---|---|
| $\Psi (\Phi^{1234})^2$ | $\lbrace 1, 4, 4 \rbrace$ | $\lbrace 3, 3, 3 \rbrace$ | 56 | 0 |
| $\Psi^2 \Phi^{1234}$ | $\lbrace 1, 1, 4 \rbrace$ | $\lbrace 2, 2, 2 \rbrace$ | 84 | 0 |
| $\Psi (\Phi^{12345})^2$ | $\lbrace 1, 5, 5 \rbrace$ | $\lbrace 3, 4, 4 \rbrace$ | 1,375 | 730 on $K_5$, then 550 |
| $\Psi^2 \Phi^{12345}$ | $\lbrace 1, 1, 5 \rbrace$ | $\lbrace 2, 2, 3 \rbrace$ | 3,000 | 975 on $K_5$, then 870 |

**Which follow from quadratic identities.**

- **$\Psi^2 \Phi^{1 \ldots m}$ follows, for $m = 4$ and $5$.** $\Psi \Phi^{1 \ldots m}$ is a combination of $\lbrace 2, m-1 \rbrace$ products, and every $\Psi \cdot \Phi$ of an $(m-1)$-part partition is a combination of $\lbrace 2, m-2 \rbrace$ products. Substituting gives the cubic identity. At $m = 4$ it has 29 right-hand terms, all of coefficient 1 except for $\Phi^{1122} \Phi^{1212} \Phi^{1221}$, which has coefficient 4. To print it: `python main.py --relations 1,1,4 2,2,2 --marked 0,1,2,3 --graph K6 --show-relations`.
- **$\Psi (\Phi^{1 \ldots m})^2$ also follows, for $m = 4$ and $5$.** The direct substitution above does not work, because only part of the products of $\Phi^{1 \ldots m}$ with a smaller partition can be rewritten without $\Phi^{1 \ldots m}$: 6 of 7 dimensions at $m = 4$ and 20 of 25 at $m = 5$. Counting directly with `--new`, every relation in these spaces is a combination of a quadratic relation times a forest polynomial. For $m = 4$ this means the spanning tree formula follows from quadratic relations on each of these graphs.

**Survey so far.** Numerical counts of the relations among all products with a given number of factors and total number of parts. A relation is inherited if it is a combination of relations with one factor fewer times a forest polynomial. For $m = 4$, these inherited counts match an exact calculation over the rationals for the cases tested on $K_5$ in `tests/test_relations.py`.

| Case | Graphs | New relations |
|---|---|---|
| $m = 4$, degree 3, every total from 3 to 12 | $K_4$ to $K_8$ | 0 |
| $m = 5$, degree 3, shapes $\lbrace 1, 5, 5 \rbrace$ with $\lbrace 3, 4, 4 \rbrace$ (551 relations) | $K_6$, $K_7$ | 0 |
| $m = 5$, degree 3, shapes $\lbrace 1, 1, 5 \rbrace$ with $\lbrace 2, 2, 3 \rbrace$ (871 relations) | $K_6$, $K_7$ | 0 |
| $m = 5$, degree 3, every total from 3 to 15 | $K_7$ | 0 |
| $m = 5$, degree 3, every total from 3 to 15 except 10 | $K_6$ | 0 |
| $m = 5$, degree 3, total 10 | $K_6$ | 4 |
| $m = 4$, degree 4, every total from 4 to 16 | $K_5$, $K_6$, $K_7$ | 0 |

Relations for $m = 4$ by total, dimension on $K_5$ to $K_8$ (all inherited):

| Total | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|
| Products | 34 | 127 | 196 | 181 | 99 | 28 |
| Relations | 6 | 43 | 81 | 78 | 37 | 6 |

Relations for $m = 4$ and degree 4 by total, the same on $K_5$, $K_6$ and $K_7$ (all inherited). Totals 4, 5, 15 and 16 have no relations.

| Total | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|
| Products | 34 | 127 | 406 | 685 | 771 | 588 | 307 | 99 | 28 |
| Relations | 6 | 43 | 196 | 384 | 459 | 340 | 159 | 37 | 6 |

Relations for $m = 5$ and degree 3 by total, on $K_7$ (all inherited). Totals 3, 4, 14 and 15 have no relations. The dimensions are the same on $K_6$, except at total 10.

| Total | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|
| Products | 145 | 1,065 | 3,476 | 6,340 | 6,875 | 4,460 | 1,851 | 485 | 80 |
| Relations | 20 | 310 | 1,331 | 2,889 | 3,490 | 2,384 | 961 | 210 | 20 |

**The one exception.** At $m = 5$ and total 10, $K_6$ has 2,388 relations, of which 2,384 are inherited, while $K_7$ has 2,384, all inherited. So $K_6$ has 4 relations that are not generated by quadratic relations on $K_6$, and they do not hold on $K_7$. These are truly cubic relations, but specific to $K_6$. A second set of random points gives the same counts on $K_6$, and $K_8$ agrees with $K_7$ (2,384 relations, all inherited). 

**Where the 4 relations live.** They need the three shapes $\lbrace 2, 3, 5 \rbrace$, $\lbrace 2, 4, 4 \rbrace$ and $\lbrace 3, 3, 4 \rbrace$ together: none of the other 14 combinations of the shapes of total 10 has a new relation, and $\lbrace 1, 4, 5 \rbrace$ is not needed. Modulo inherited relations, the permutations of the marked vertices act on them as the standard 4-dimensional representation of $S_5$ (the character on the classes $e$, $(12)$, $(12)(34)$, $(123)$, $(123)(45)$, $(1234)$, $(12345)$ is $4, 2, 0, 1, -1, 0, -1$).

**An explicit relation.** So there is a representative fixed by the $S_4$ permuting the first four marked vertices. The sparsest one found by a random search has 194 terms in 18 orbits of $S_4$. It may not be the sparsest possible. Each row below stands for the sum over the distinct products in the orbit, under permuting the first four positions of every pattern, all with the same coefficient.

| Coefficient | Orbit size | Representative product |
|---|---|---|
| $-8$ | 3 | $\Phi^{11112} \Phi^{11234} \Phi^{12334}$ |
| $8$ | 3 | $\Phi^{11112} \Phi^{11223} \Phi^{12345}$ |
| $-12$ | 4 | $\Phi^{11122} \Phi^{11123} \Phi^{12345}$ |
| $6$ | 4 | $\Phi^{11123} \Phi^{11123} \Phi^{12344}$ |
| $-12$ | 6 | $\Phi^{11223} \Phi^{12123} \Phi^{12234}$ |
| $4$ | 6 | $\Phi^{11123} \Phi^{11213} \Phi^{12334}$ |
| $-5$ | 12 | $\Phi^{11122} \Phi^{11232} \Phi^{12345}$ |
| $-3$ | 12 | $\Phi^{11123} \Phi^{12311} \Phi^{12234}$ |
| $-2$ | 12 | $\Phi^{11123} \Phi^{11223} \Phi^{12344}$ |
| $-1$ | 12 | $\Phi^{11112} \Phi^{11232} \Phi^{12345}$ |
| $1$ | 12 | $\Phi^{11112} \Phi^{11234} \Phi^{12343}$ |
| $3$ | 12 | $\Phi^{11123} \Phi^{11232} \Phi^{12334}$ |
| $3$ | 12 | $\Phi^{11123} \Phi^{11232} \Phi^{12344}$ |
| $5$ | 12 | $\Phi^{11122} \Phi^{11234} \Phi^{12343}$ |
| $5$ | 12 | $\Phi^{11123} \Phi^{11233} \Phi^{12334}$ |
| $12$ | 12 | $\Phi^{11122} \Phi^{11234} \Phi^{12134}$ |
| $-3$ | 24 | $\Phi^{11123} \Phi^{11233} \Phi^{12134}$ |
| $-2$ | 24 | $\Phi^{11123} \Phi^{11223} \Phi^{12314}$ |

Expanding all 194 products into monomials on $K_6$ gives exactly 0, so the relation holds exactly. It is nonzero at a random integer point on $K_7$. That it is not inherited was checked modulo one prime. Sampling errors could only make the inherited space too large, so they could not cause this. Moving the fixed vertex to each of the 5 marked vertices gives 5 relations, and by the character above any 4 of them span the new part, with their sum inherited.

## Open questions

- Quadratic relations generate all the relations in the surveyed cases on the largest graphs, and the only exception is on $K_6$ at $m = 5$. Is the ideal of all relations generated in degree 2 once $n$ is large enough? Quartics at $m = 5$ and cubics at $m = 6$ have not been tested.
- Why does total 10 alone have extra relations on $K_6$ at $m = 5$, and is there a closed form for the 194-term relation?
- How does the spanning tree formula follow from quadratic relations? The counts show that it does at $m = 4$, but not how, and larger $m$ has not been checked.
- The 5-vertex product $\Psi (\Phi^{12345})^2$ is not a case of the formula, whose 5-vertex case has degree 4 and shape $\lbrace 1, 5, 5, 5 \rbrace$. Does it have a similar closed form?
- Not tested: applying the all-minors theorem to larger minors of $H$ should give similar formulas with spanning forests of $K_m$ in place of spanning trees.
