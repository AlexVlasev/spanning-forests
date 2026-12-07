from spanning_forests import Graph, Marking, complete_graph

marking = Marking(Graph(complete_graph(6)), [0, 1, 2, 3])

marking.relation_counts([(2, 3)])  # RelationCounts(products=42, dimension=8, inherited=0, new=8)
marking.find_relations([(2, 3)])   # a basis of the relations, with coprime integer coefficients
solution = marking.expand_product(('1111', '1234', '1234'), [(3, 3, 3)], verify=True)

print(solution.report())
print('\nThe full identity:\n')
print(solution.identity())

