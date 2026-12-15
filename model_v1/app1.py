
from LLMNetwork import LLMNetwork,Task
from PromptNetwork import PromptNetwork
from AnswerNetwork import AnswerNetwork
import random
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict, deque
from typing import List, Tuple, Dict

from collections import defaultdict, deque

def has_path(graph, start, target, visited):
    """Check if target is reachable from start (DFS)"""
    if start == target:
        return True
    visited.add(start)
    for neighbor in graph[start]:
        if neighbor not in visited and has_path(graph, neighbor, target, visited):
            return True
    return False

def topological_groups(vertices, edges):
    """Return nodes grouped by execution layers using Kahn's algorithm"""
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
            queue.popleft()
    return groups

def filter_aov_edges_directed(vertices, edges, threshold):
    """
    Build a valid AOV network:
    1. Keep edges with similarity >= threshold
    2. Avoid cycles by checking reachability before adding edges
    3. Return final DAG edges + grouped execution layers
    """
    # Step 1: Filter edges by similarity
    edges = [e for e in edges if e[2] >= threshold]
    # Step 2: Sort edges by similarity descending
    edges.sort(key=lambda x: -x[2])

    # Step 3: Build DAG incrementally
    graph = defaultdict(list)
    final_edges = []

    for u, v, sim in edges:
        # Check if v already reaches u → adding u→v creates cycle
        if has_path(graph, v, u, set()):
            continue  # Skip this edge to avoid cycle
        graph[u].append(v)
        final_edges.append((u, v, sim))

    # Step 4: Generate topological groups
    groups = topological_groups(vertices, final_edges)
    return final_edges, groups


def build_aov_network(vertices: List[str], edges: List[Tuple[int, int]]) -> nx.DiGraph:
    """
    Build a directed acyclic graph (AOV network) for sub-questions.
    """
    G = nx.DiGraph()
    for i, q in enumerate(vertices):
        G.add_node(i, label=vertices[i])
    G.add_edges_from(edges)
    return G

def visualize_aov_network(G: nx.DiGraph,output_path=None):
    """
    Visualize the AOV network using NetworkX.
    """
    pos = nx.spring_layout(G, seed=42)
    labels = nx.get_node_attributes(G, 'label')
    
    plt.figure(figsize=(12, 8))
    nx.draw(G, pos, with_labels=True, labels=labels, node_size=3000,
            node_color="skyblue", font_size=10, arrowsize=20, edge_color="gray")
    plt.title("AOV Network of Questions")
    if output_path!=None:
        plt.savefig(output_path)

if __name__=="__main__":
    question = "How can AI improve breast cancer early detection and diagnosis?"
    
    pmt_net=PromptNetwork()
    llm_net=LLMNetwork()
    ans_net=AnswerNetwork()

    # Step 1: get sub questions
    sub_questions, llm_edges, G = pmt_net.generate_aov_LLM(question, '', '')
    print("Sub-questions by LLM:")
    for i, q in enumerate(sub_questions):
        print(f"{i}. {q}")
        
    # Step 2: generate AOV network
    edges, G, edge_sims = pmt_net.generate_aov_semantics(sub_questions, threshold=0.6)
    print("Dependencies by semantics:")
    for edge in edges:
        print(f"{edge[0]}  -->  {edge[1]}")


    # Step 3: Construct task network
    t_vertices = [f'q{id+1}' for id in range(len(sub_questions))]
    t_edges = [(t_vertices[edge[0]],t_vertices[edge[1]]) for edge in edges]
    t_edge_sims= [(t_vertices[edge[0]],t_vertices[edge[1]],float(edge[2])) for edge in edge_sims]

    # Step 4: fix the graph into DAG
    t_edges, t_groups = filter_aov_edges_directed(t_vertices, t_edge_sims, threshold=0.5)

    # Define tasks
    t_tasks=[]
    for idx,q in enumerate(sub_questions):
        task = Task(t_vertices[idx], client=llm_net.clients[random.randint(0, 9)], model="qwen2.5:0.5b", input=q, data={})
        t_tasks.append(task)
    print(t_vertices)
    print(t_edges)
    for t in t_tasks:
        t.info()
    # illustrate AOV network
    visualize_aov_network(build_aov_network(t_vertices,edges=[(t_vertices.index(edge[0]),t_vertices.index(edge[1])) for edge in t_edges]),output_path='ollama/model_v1/output/AOV.png')
    print()
    print('vertices:',t_vertices)
    print()
    print('edges:',t_edges)
    print()
    print('groups:',t_groups)
