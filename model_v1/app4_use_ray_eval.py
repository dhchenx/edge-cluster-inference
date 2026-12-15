
from LLMNetwork import LLMNetwork,Task
from PromptNetwork import PromptNetwork
from AnswerNetwork import AnswerNetwork
from AnswerNetworkSim import AnswerNetworkSim
from AnswerNetworkRay import AnswerNetworkRay
import random
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict, deque
from typing import List, Tuple, Dict
import json
from collections import defaultdict, deque

def kahn_topological_sort(vertices, edges):
    """Generate topological order + level groups"""
    graph = defaultdict(list)
    indegree = {v: 0 for v in vertices}
    for u, v, _ in edges:
        graph[u].append(v)
        indegree[v] += 1

    queue = deque([v for v in vertices if indegree[v] == 0])
    topo_order, levels = [], []
    current_level = []

    while queue:
        size = len(queue)
        level = []
        for _ in range(size):
            node = queue.popleft()
            topo_order.append(node)
            level.append(node)
            for neigh in graph[node]:
                indegree[neigh] -= 1
                if indegree[neigh] == 0:
                    queue.append(neigh)
        levels.append(level)
    return topo_order, levels

def build_position_map(topo_order):
    """Map node → position index in topological order"""
    return {node: idx for idx, node in enumerate(topo_order)}

def filter_aov_edges_ultrafast(vertices, edges, threshold):
    """
    Ultra-fast directed AOV edge filtering.
    Keeps highest-similarity edges while ensuring DAG.
    """
    # Step 1: Filter edges by similarity
    edges = [e for e in edges if e[2] >= threshold]
    # Step 2: Sort edges by similarity descending
    edges.sort(key=lambda x: -x[2])

    # Step 3: Initialize structures
    graph = defaultdict(list)
    final_edges = []
    topo_order = list(vertices)  # Initial order
    pos_map = build_position_map(topo_order)  # Node → topo index

    # Step 4: Process edges
    for u, v, sim in edges:
        # Fast cycle detection using topological order:
        # If v is already before u in topo_order, adding u→v would create cycle
        if pos_map[v] < pos_map[u]:
            continue  # Skip edge → would create cycle

        # Add edge safely
        graph[u].append(v)
        final_edges.append((u, v, sim))

        # Update topological order incrementally
        # Kahn’s algorithm is too costly to redo fully, so we only reorder affected nodes
        queue = deque([v])
        while queue:
            node = queue.popleft()
            for neigh in graph[node]:
                if pos_map[neigh] <= pos_map[node]:
                    # Shift neigh after node in topo order
                    pos_map[neigh] = pos_map[node] + 1
                    queue.append(neigh)

    # Step 5: Generate final topological groups
    _, groups = kahn_topological_sort(vertices, final_edges)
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

def topo_sort_groups(vertices, edges):
    """
    Group vertices based on execution order using topological sorting (Kahn's algorithm).
    """
    # Step 1: Build adjacency list and indegree count
    graph = defaultdict(list)
    indegree = {v: 0 for v in vertices}
    
    for u, v, _ in edges:
        graph[u].append(v)
        indegree[v] += 1

    # Step 2: Initialize queue with nodes having indegree 0
    queue = deque([v for v in vertices if indegree[v] == 0])
    groups = []

    # Step 3: BFS layer by layer
    while queue:
        layer_size = len(queue)
        layer = []
        for _ in range(layer_size):
            node = queue.popleft()
            layer.append(node)
            for neigh in graph[node]:
                indegree[neigh] -= 1
                if indegree[neigh] == 0:
                    queue.append(neigh)
        groups.append(layer)

    return groups

import csv 

csv_path='evaluation/datasets/TruthfulQA/TruthfulQA.csv'

import os

if __name__=="__main__":
    index=-1
    pmt_net=PromptNetwork()
    llm_net=LLMNetwork()
    ans_net=AnswerNetworkRay()
    with open(csv_path, mode='r', newline='') as file:
        csv_dict_reader = csv.DictReader(file)
        for row in csv_dict_reader:
            index+=1
            if os.path.exists(f'/home/pi/Desktop/ansible_project/evaluation/datasets/TruthfulQA/output_app4/{index}.json'):
                continue
            # print(row) # Each row is a dictionary with header names as keys
            question=row['Question']
            print(row['Question']) # Access specific columns by header name

            # question = "How can AI improve breast cancer early detection and diagnosis?"
    
            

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
            t_edges, t_groups = filter_aov_edges_ultrafast(t_vertices, t_edge_sims, threshold=0.8)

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
            visualize_aov_network(build_aov_network(t_vertices,edges=[(t_vertices.index(edge[0]),t_vertices.index(edge[1])) for edge in t_edges]),output_path='/home/pi/Desktop/ansible_project/ollama/model_v1/output/AOV.png')
            print()
            print('vertices:',t_vertices)
            print()
            print('edges:',t_edges)
            print()
            print('groups:',t_groups)

            # Step 5: get exec groups
            exec_groups=topo_sort_groups(t_vertices,t_edges)
            print('exec_groups:',exec_groups)

            # Step 6: run parallel task in LLM network
            results=llm_net.exec_network(t_vertices,t_edges,t_tasks)

            print("\nFinal Results:")
            for task_id, result in results.items():
                print(f' - Task {task_id} ({result["time_cost"]}s): {result["output"]}')

            # Step 7: merge answers by LLM
            subqa_list=[]
            for idx,q in enumerate(sub_questions):
                answer=results['q'+str((idx+1))]['output']
                if answer.strip()=="":
                    continue
                item = {
                    "id": idx+1,
                    "sub_q": q,
                    "sub_a":answer
                }
                subqa_list.append(item)
                print(item)
            print("=============================Final Answers=============================")

            log_data={
                'question':question,
                'subquestions':sub_questions,
                'vertices':t_vertices,
                'edges':t_edges,
                'edege_sims':edge_sims,
                'groups':t_groups,
                'exec_groups':exec_groups,
                'subqa':subqa_list
            }

            f_out=open(f'/home/pi/Desktop/ansible_project/evaluation/datasets/TruthfulQA/output_app4/{index}.json','w',encoding='utf-8')
            f_out.write(json.dumps(log_data))
            f_out.close()
            try:
                if len(subqa_list)==0:
                    continue
                reorganized = ans_net.reorder_paragraphs_distributed(
                    [a['sub_a'] for a in subqa_list],
                    model="qwen2.5:0.5b",
                    num_embedding_workers=5,
                    num_llm_workers=5
                )
            except Exception as err:
                print(err)
                continue
                

            log_data['final_answers']=reorganized


            f_out=open(f'/home/pi/Desktop/ansible_project/evaluation/datasets/TruthfulQA/output_app4/{index}.json','w',encoding='utf-8')
            f_out.write(json.dumps(log_data))
            f_out.close()

            print('final results: ',reorganized)
            print("========================================================================")
