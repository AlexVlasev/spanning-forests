"""
Graphs, their spanning trees, and their spanning forest polynomials. See
docs/forest-polynomials.md.
"""

import itertools

import numpy as np

from spanning_forests.aliases import AdjacencyMatrix, MarkedVertices, LabelPattern
from spanning_forests.polynomial import MultilinearPolynomial

# Patterns label the parts of a partition with the digits 1 to 9
MAX_PARTS = 9

type LabelPolyMap = dict[LabelPattern, MultilinearPolynomial]


def complete_graph(n: int) -> AdjacencyMatrix:
    """The adjacency matrix of the complete graph K_n."""
    return [[0 if i == j else 1 for j in range(n)] for i in range(n)]


def check_pattern(pattern: LabelPattern, num_marked: int) -> None:
    """Raises a ValueError unless pattern is a partition of num_marked vertices in standard form."""
    labels = dict()
    standard = ''.join(labels.setdefault(c, str(len(labels) + 1)) for c in pattern)
    if pattern != standard or len(pattern) != num_marked:
        raise ValueError(
            f'expected {num_marked} digits numbering the parts in order of first appearance, '
            f'like 1213, got {pattern!r}'
        )


class Graph:
    """
    The Graph class helps manage spanning forests and their associated polynomials.

    During initialization, the class enumerates all spanning trees and constructs
    the tree and graph polynomials. Those are then used to build the spanning forest
    polynomials used by the rest of the package.

    The class relies heavily on bitwise operations and Numpy to speed up constructions
    and computations. It supports vertex marking and label patterns.
    """

    def __init__(self, matrix: AdjacencyMatrix) -> None:
        self.num_vertices = len(matrix)

        self.edges = []
        self.edge_vars = []
        for i in range(self.num_vertices):
            for j in range(i + 1, self.num_vertices):
                if matrix[i][j]:
                    self.edges.append((i, j))
                    self.edge_vars.append(f'e({i},{j})')

        self.num_edges = len(self.edges)
        self.trees = self._enumerate_trees()

        edge_mask = (1 << self.num_edges) - 1
        self.tree_poly = MultilinearPolynomial(self.edge_vars, {tree: 1 for tree in self.trees})

        polynomial_terms = {edge_mask ^ tree_mask: 1 for tree_mask in self.trees}
        self.graph_poly = MultilinearPolynomial(self.edge_vars, polynomial_terms)

        # Cache of forest polynomials by (marked vertices, number of parts)
        self._forest_polynomials = dict()

    def _is_connected(self, excluded: set[int]) -> bool:
        """
        Given an index set of excluded edges, perform path finding
        to check if the graph remains connected.
        """
        neighbours = [[] for _ in range(self.num_vertices)]
        for e, (i, j) in enumerate(self.edges):
            if e not in excluded:
                neighbours[i].append(j)
                neighbours[j].append(i)

        seen = {0}
        stack = [0]
        while stack:
            for neighbour in neighbours[stack.pop()]:
                if neighbour in seen:
                    continue
                seen.add(neighbour)
                stack.append(neighbour)

        return len(seen) == self.num_vertices

    def _enumerate_trees(self) -> list[int]:
        """
        Lists every spanning tree as a bitmask of its edges. This is done by
        a recursive search starting at the first edge where every vertex is
        a component, and merging components once they are connected by that edge,
        before moving on to the next edge in the graph.
        """
        trees = []
        excluded = set()

        def search(e: int, tree: int, size: int, components: list[int]) -> None:
            if size == self.num_vertices - 1:
                trees.append(tree)
                return

            i, j = self.edges[e]
            component_i, component_j = components[i], components[j]
            if component_i != component_j:
                merged = []
                for component in components:
                    if component == component_j:
                        merged.append(component_i)
                    else:
                        merged.append(component)
                search(e + 1, tree | (1 << e), size + 1, merged)

            excluded.add(e)
            if self._is_connected(excluded):
                search(e + 1, tree, size, components)
            excluded.remove(e)

        if self._is_connected(excluded):
            search(0, 0, 0, list(range(self.num_vertices)))
        return trees

    def pattern(self, forest: int, marked: MarkedVertices) -> LabelPattern:
        """
        Labels each marked vertex by the tree index of the forest that contains it,
        numbering the trees in order of first appearance, e.g. '1213'.
        """
        parent = list(range(self.num_vertices))

        def find(v: int) -> int:
            while parent[v] != v:
                v = parent[v]
            return v

        for bit in _bits(forest):
            i, j = self.edges[bit.bit_length() - 1]
            parent[find(i)] = find(j)

        labels = dict()
        patterns = []
        for v in marked:
            label = labels.setdefault(find(v), len(labels) + 1)
            patterns.append(str(label))
        return ''.join(patterns)

    def forest_polynomials(self, marked: MarkedVertices, num_parts: int) -> LabelPolyMap:
        """
        The spanning forest polynomial of every partition of the marked vertices
        into num_parts parts, keyed by pattern, and cached.
        """
        self._check_marked(marked)
        if not 1 <= num_parts <= MAX_PARTS:
            raise ValueError(f'expected 1 to {MAX_PARTS} parts, got {num_parts}')

        key = (tuple(marked), num_parts)
        if key not in self._forest_polynomials:
            self._forest_polynomials[key] = self._compute_forest_polynomials(marked, num_parts)

        # A copy, so that callers cannot change the cached dict
        return dict(self._forest_polynomials[key])

    def _check_marked(self, marked: MarkedVertices) -> None:
        if len(set(marked)) != len(marked):
            raise ValueError(f'marked vertices must be distinct, got {list(marked)}')
        for v in marked:
            if not 0 <= v < self.num_vertices:
                raise ValueError(f'the graph has no vertex {v}')

    def _compute_forest_polynomials(self, marked: MarkedVertices, num_parts: int) -> LabelPolyMap:
        """For 64 edges or fewer, uses Numpy arrays for better performance"""
        if self.num_edges <= 64 and self.trees:
            forests = self._forests_numpy(num_parts)
        else:
            forests = self._forests(num_parts)

        terms = dict()
        for forest in forests:
            pattern = self.pattern(forest, marked)
            if len(set(pattern)) != num_parts:
                continue
            terms.setdefault(pattern, dict())[forest] = 1

        poly_map = dict()
        for pattern in sorted(terms):
            poly_map[pattern] = MultilinearPolynomial(self.edge_vars, terms[pattern])

        return poly_map

    def _forests(self, num_parts: int) -> set[int]:
        """The distinct bitmasks of every spanning tree minus num_parts - 1 of its edges."""
        forests = set()
        for tree in self.trees:
            for removed in itertools.combinations(_bits(tree), num_parts - 1):
                forests.add(tree ^ sum(removed))
        return forests

    def _forests_numpy(self, num_parts: int) -> list[int]:
        """
        The distinct bitmasks of every spanning tree minus num_parts - 1 of its
        edges, computed for all trees at once, for graphs with at most 64 edges.
        """
        trees = np.array(self.trees, dtype=np.uint64)
        edges = np.arange(self.num_edges, dtype=np.uint64)

        contains = (trees[:, None] >> edges) & np.uint64(1)
        positions = np.nonzero(contains)[1].reshape(len(trees), self.num_vertices - 1)
        bits = np.uint64(1) << positions.astype(np.uint64)

        forests = []
        for removed in itertools.combinations(range(self.num_vertices - 1), num_parts - 1):
            forests.append(trees ^ bits[:, list(removed)].sum(axis=1, dtype=np.uint64))

        # With more parts than vertices there are no edges to remove that way
        if not forests:
            return []

        return [int(forest) for forest in np.unique(np.concatenate(forests))]

    def forest_polynomial(
        self, marked: MarkedVertices, pattern: LabelPattern
    ) -> MultilinearPolynomial:
        """
        Get the spanning forest polynomial of a single partition of
        the marked vertices. It's empty if no spanning forest induces it.
        """
        check_pattern(pattern, len(marked))
        self._check_marked(marked)
        if set(pattern) == {'1'}:
            return self.tree_poly
        polys = self.forest_polynomials(marked, len(set(pattern)))
        return polys.get(pattern, MultilinearPolynomial(self.edge_vars, dict()))


def _bits(mask: int) -> list[int]:
    """The set bits of a bitmask, each as a bitmask of its own, from the lowest."""
    bits = []
    while mask:
        low = mask & -mask
        bits.append(low)
        mask ^= low
    return bits
