def topo_sort(graph):
    """依赖在前的拓扑序。graph: {节点: [依赖的节点, ...]}；存在环时抛出 ValueError。"""
    order, seen = [], set()

    def visit(n):
        if n in seen:
            return
        for d in graph.get(n, []):
            visit(d)
        seen.add(n)
        order.append(n)

    for n in graph:
        visit(n)
    return order
