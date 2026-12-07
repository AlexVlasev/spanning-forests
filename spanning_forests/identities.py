"""
Searches for quadratic identities between spanning forest polynomials,

    phi_P * phi_Q = sum of c(P_i, Q_j) * phi_P_i * phi_Q_j

where P_i and Q_j range over all partitions of the marked vertices into a
fixed number of parts.
"""

import logging
from collections.abc import Collection
from typing import cast

import sympy as sym

from spanning_forests.aliases import Equation, MarkedVertices, LabelPattern
from spanning_forests.graph import Graph, LabelPolyMap
from spanning_forests.linear.equations import exact_equations
from spanning_forests.linear.evaluation import numeric_equations
from spanning_forests.linear.modular import solve_modular
from spanning_forests.polynomial import MultilinearPolynomial
from spanning_forests.solution import Solution

logger = logging.getLogger(__name__)


class Problem:
    """
    Helper class that stores details for a given problem: the label patterns P and Q,
    as well as the polynomials phi_P, phi_Q (LHS) and phi_P_i, phi_Q_j (RHS) of

        phi_P * phi_Q = sum of c(P_i, Q_j) * phi_P_i * phi_Q_j.

    the polynomials for P_i and Q_i are keyed by pattern and the unknowns c(P_i, Q_i)
    are referenced by (phi_P_i, phi_Q_j) pairs.
    """

    def __init__(
        self,
        P: LabelPattern,
        Q: LabelPattern,
        phi_P: MultilinearPolynomial,
        phi_Q: MultilinearPolynomial,
        rhs_P: LabelPolyMap,
        rhs_Q: LabelPolyMap,
    ) -> None:
        self.P = P
        self.Q = Q
        self.phi_P = phi_P
        self.phi_Q = phi_Q
        self.rhs_P = rhs_P
        self.rhs_Q = rhs_Q
        self.pairs = [(p, q) for p in rhs_P for q in rhs_Q]


class IdentitySolver:
    """Searches for identities between the forest polynomials of a graph with marked vertices."""

    def __init__(self, graph: Graph, marked: MarkedVertices) -> None:
        self.graph = graph
        self.marked = marked

    def problem(self, P: LabelPattern, Q: LabelPattern, balanced: bool = False) -> Problem:
        """
        Construct the Problem for patterns P and Q. By default, the P_i and Q_i terms have
        one more and one less part than P and Q, respectively. When balanced=True,
        the numbers of parts are balanced instead, with the P_i terms having fewer.
        """
        parts_P, parts_Q = len(set(P)), len(set(Q))
        if balanced:
            return self._problem(P, Q, (parts_P + parts_Q) // 2, (parts_P + parts_Q + 1) // 2)
        return self._problem(P, Q, parts_P + 1, parts_Q - 1)

    def _problem(self, P: LabelPattern, Q: LabelPattern, parts_P: int, parts_Q: int) -> Problem:
        phi_P = self.graph.forest_polynomial(self.marked, P)
        phi_Q = self.graph.forest_polynomial(self.marked, Q)
        logger.info(f'Polynomials {P} and {Q} have {len(phi_P)} and {len(phi_Q)} terms')

        rhs_P = self.graph.forest_polynomials(self.marked, parts_P)
        rhs_Q = self.graph.forest_polynomials(self.marked, parts_Q)
        logger.info(
            f'Found {len(rhs_P)} P_i with {parts_P} parts and '
            f'{len(rhs_Q)} Q_j with {parts_Q} parts'
        )

        return Problem(P, Q, phi_P, phi_Q, rhs_P, rhs_Q)

    def exact_system(
        self,
        problem: Problem,
        chunk_edges: int = 8,
        use_numpy: bool = True,
    ) -> set[Equation]:
        """Construct the exact linear system of equations for a given Problem."""
        logger.info(f'Multiplying {len(problem.pairs) + 1} pairs of polynomials')
        equations = exact_equations(
            problem, self.graph.num_edges, chunk_edges=chunk_edges, use_numpy=use_numpy
        )
        logger.info(f'Found {len(equations)} distinct equations')
        return equations

    def numeric_system(
        self,
        problem: Problem,
        extra_points: int = 10,
        seed: int = 0,
        use_numpy: bool = True,
    ) -> list[Equation]:
        """Construct a numeric linear system of equations for a given Problem by
        evaluating the polynomials at random points."""
        logger.info(f'Evaluating polynomials at {len(problem.pairs) + extra_points} random points')
        return numeric_equations(
            problem,
            self.graph.num_edges,
            extra_points=extra_points,
            seed=seed,
            use_numpy=use_numpy,
        )

    def verify_solution(self, solution: Solution) -> bool:
        """
        Use symbolic computation to confirm that every member of a family
        from a solution is an identity on the graph. See docs/verification.md.
        """
        first_P, first_Q = next(iter(solution.coefficients))
        P, Q = solution.lhs
        problem = self._problem(P, Q, len(set(first_P)), len(set(first_Q)))
        return self._verify(problem, solution)

    def _verify(self, problem: Problem, solution: Solution) -> bool:
        logger.info('Verifying solution symbolically')
        coefficients = [solution.coefficients[pair] for pair in problem.pairs]

        for row, constant in self.exact_system(problem):
            lhs_terms = []
            for entry, coefficient in zip(row, coefficients):
                if not entry:
                    continue
                lhs_terms.append(entry * coefficient)

            lhs = sum(lhs_terms, sym.Integer(0))
            if sym.expand(lhs - constant) != 0:
                return False

        return True

    def solve_system(
        self,
        equations: Collection[Equation],
        num_vars: int,
        modular: bool = True,
    ) -> tuple[sym.Expr, ...] | None:
        """
        Solve the linear system of equations symbolically. The general solution
        is a tuple of sympy expressions in free parameters x_0, x_1, ..., or None
        if there is no solution. It uses a quicker solver modulo primes by default,
        or falls back to a linear solver over the rationals, which is much slower.
        """
        logger.info('Solving linear system')
        if modular:
            return solve_modular(equations, num_vars)

        unknowns = sym.symbols(f'x_:{num_vars}')
        equations = sorted(equations)  # For consistent parametrization

        A = sym.Matrix([row for row, _ in equations])
        b = sym.Matrix([constant for _, constant in equations])
        solutions = sym.linsolve((A, b), unknowns)

        return cast(tuple[sym.Expr, ...], solutions.args[0].args) if solutions.args else None

    def solve_problem(
        self,
        P: LabelPattern,
        Q: LabelPattern,
        balanced: bool = False,
        verify: bool = False,
        modular: bool = True,
    ) -> Solution | None:
        """
        Use random evaluations to find the family of identities for phi_P * phi_Q
        as a sum over phi_P_i * phi_Q_j terms. With verify=True, the family is
        also confirmed symbolically, which is much slower.
        """
        problem = self.problem(P, Q, balanced)
        logger.info(f'Solving for {len(problem.pairs)} unknowns')

        equations = self.numeric_system(problem)
        values = self.solve_system(equations, len(problem.pairs), modular)
        if values is None:
            return None

        solution = Solution((P, Q), dict(zip(problem.pairs, values)))
        if verify:
            # Can only fail if the random points were degenerate
            solution.verified = self._verify(problem, solution)

        return solution
