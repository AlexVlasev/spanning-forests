from spanning_forests import Graph, IdentitySolver, complete_graph

solver = IdentitySolver(Graph(complete_graph(6)), marked=[0, 1, 2, 3])

solution = solver.solve_problem('1111', '1234', balanced=True, verify=True)
solution.coefficients  # maps (P_i, Q_j) pattern pairs to coefficients, with free parameters
solution.dimension     # 8
solution.verified      # True

print(solution.report())
print('\nFull identity:\n')
print(solution.identity())
