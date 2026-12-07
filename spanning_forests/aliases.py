"""Type aliases shared by the modules."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

type LabelPattern = str
"""A vertex labeling pattern like 1213."""

type LabelProduct = tuple[LabelPattern, ...]
"""A tuple of label patterns used to display products like 111 x 123."""

type RelationShape = tuple[int, ...]
"""A tuple of int's representing dimensions for the number of parts in a product."""

type MarkedVertices = Sequence[int]
"""A tuple representing which vertices to mark in a given graph"""

type Point = list[int]
"""
A list of integers representing a point for the evaluation of equations.
Each edge of the graph is positionally associated with a value in the point.
"""

type AdjacencyMatrix = list[list[int]]

type Equation = tuple[tuple[int, ...], int]
"""A pair of row coefficients and a constant representing a linear equation"""

type IntArray = NDArray[np.int64]
type UIntArray = NDArray[np.uint64]
