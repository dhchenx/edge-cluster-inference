from collections import defaultdict, deque

class UnionFind:
    def __init__(self, nodes):
        self.parent = {n: n for n in nodes}
    
    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    
    def union(self, x, y):
        px, py = self.find(x), self.find(y)
        if px == py:
            return False  # Cycle detected
        self.parent[py] = px
        return True

def topological_groups(vertices, edges):
    graph = defaultdict(list)
    indegree = {v: 0 for v in vertices}
    for u, v, _ in edges:
        graph[u].append(v)
        indegree[v] += 1

    queue = deque([v for v in vertices if indegree[v] == 0])
    groups = []
    while queue:
        layer = list(queue)
        groups.append(layer)
        for node in layer:
            for neigh in graph[node]:
                indegree[neigh] -= 1
                if indegree[neigh] == 0:
                    queue.append(neigh)
        for node in layer:
            queue.popleft()
    return groups

def filter_aov_edges_highperf(vertices, edges, threshold):
    """
    High-performance version:
    - Keep edges >= threshold
    - Use Union-Find to prevent cycles
    - Return DAG edges + node groups
    """
    # Step 1: Filter edges by similarity
    edges = [e for e in edges if e[2] >= threshold]
    
    # Step 2: Sort edges by similarity descending (keep higher similarity first)
    edges.sort(key=lambda x: -x[2])
    
    # Step 3: Incrementally add edges if no cycle
    uf = UnionFind(vertices)
    final_edges = []
    for u, v, sim in edges:
        # Temporarily treat edge as undirected for Union-Find check
        # If adding creates cycle, skip it
        if uf.union(u, v):
            final_edges.append((u, v, sim))
    
    # Step 4: Generate topological groups
    groups = topological_groups(vertices, final_edges)
    
    return final_edges, groups

if __name__=="__main__":
    vertices = ["A", "B", "C", "D", "E"]
    edges = [
        ("A", "B", 0.9),
        ("B", "C", 0.85),
        ("C", "A", 0.7),   # forms a cycle
        ("C", "D", 0.95),
        ("D", "E", 0.8)
    ]
    threshold = 0.75

    final_edges, groups = filter_aov_edges_highperf(vertices, edges, threshold)
    print("Final Edges:", final_edges)
    print("Node Groups:", groups)
