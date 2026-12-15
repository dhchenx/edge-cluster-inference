
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import matplotlib.cm as cm
from ollama import Client
import time
import concurrent.futures
from typing import List, Dict, Any

class Task:
    def __init__(self, task_id: str, client: Client, model: str, input: str, data: dict):
        self.task_id = task_id
        self.client = client
        self.model = model
        self.input = input
        self.data = data

    def info(self):
        print(self.task_id,self.client,self.model,self.input,self.data)

    def run(self, previous_results: Dict[str, Any]) -> Any:
        """
        Execute the task using its parameters + previous group's results.
        Replace this with real ML/AI processing.
        """
        start_time=time.time()
        print(f"[START] Task {self.task_id} | client={self.client} | model={self.model} "
              f"| input={self.input} | data={self.data} | prev={list(previous_results.keys())}")

        # LLM processing time
        response = self.client.chat(model=self.model, messages=[
        {
            'role': 'user',
            'content': self.input,
        },
        ],think = False)
        answer=response['message']['content']
        print(answer)
        
        end_time=time.time()
        time_cost=end_time-start_time
        

        # Simulate computation result
        result = {
            "task_id": self.task_id,
            "client": self.client,
            "model": self.model,
            "input": self.input,
            "data": self.data,
            "prev_results_used": list(previous_results.keys()),
            "output": answer,
            "time_cost":round(time_cost,2)
        }

        print(f"[DONE] Task {self.task_id}")
        return result

class LLMNetwork:
    def __init__(self):
        self.host_nos=[i for i in range(10)]
        self.host_ids=['221','222','223','224','225','226','227','228','229','230']
        self.hosts=[f'http://192.168.1.{i}:11434' for i in self.host_ids]
        self.clients=[]
        for host in self.hosts:
            client = Client(
                host=host
            )
            self.clients.append(client)
    
    def get_client(self,no):
        return self.clients[no]
    
    def get_model_result(self,client_no,model_name,input):
        response = self.clients[client_no].chat(model=model_name, messages=[
        {
            'role': 'user',
            'content': input,
        },
        ],think = False)
        answer= response.message.content
        return answer
    
    def get_model_result_by_client(self,client,model_name,input):
        response = client.chat(model=model_name, messages=[
        {
            'role': 'user',
            'content': input,
        },
        ],think = False)
        answer= response.message.content
        return answer
    
    def pre_process(self):
        pass

    def execute_task_group(self,task: Task, previous_results: Dict[str, Any]):
        """Wrapper to execute a task in parallel."""
        return task.task_id, task.run(previous_results)

    def execute_groups(self,groups: List[List[Task]], executor_type="thread", max_workers=None):
        """
        Execute task groups sequentially; tasks in a group run in parallel.
        Each task receives previous group's results as input.
        Records all intermediate task results.

        Parameters:
            groups (list[list[Task]]): Task groups.
            executor_type (str): "thread" or "process".
            max_workers (int): Number of parallel workers per group.

        Returns:
            Dict[str, Any]: Dictionary of all task results.
        """
        all_results = {}
        previous_group_results = {}

        Executor = (concurrent.futures.ThreadPoolExecutor
                    if executor_type == "thread"
                    else concurrent.futures.ProcessPoolExecutor)

        for group_index, group in enumerate(groups, start=1):
            print(f"\n=== Executing Group {group_index} ({len(group)} tasks) ===")

            with Executor(max_workers=max_workers) as executor:
                # Submit tasks in this group
                future_to_task = {
                    executor.submit(self.execute_task_group, task, previous_group_results): task
                    for task in group
                }

                # Collect results
                current_group_results = {}
                for future in concurrent.futures.as_completed(future_to_task):
                    task = future_to_task[future]
                    try:
                        task_id, result = future.result()
                        current_group_results[task_id] = result
                        all_results[task_id] = result
                    except Exception as e:
                        print(f"[ERROR] Task {task.task_id} failed: {e}")

            # After finishing the group, update previous_group_results
            previous_group_results = current_group_results

            print(f"=== Finished Group {group_index} ===")

        print("\nAll groups completed ✅")
        return all_results

    def parallel_groups(self,vertices, edges):
        """
        Split vertices into ordered parallel execution groups (layered topological sort).
        """
        graph = defaultdict(list)
        in_degree = {v: 0 for v in vertices}

        for u, v, sim in edges:
            graph[u].append(v)
            in_degree[v] += 1

        queue = deque([v for v in vertices if in_degree[v] == 0])
        groups = []

        while queue:
            current_group = list(queue)
            groups.append(current_group)

            for _ in range(len(queue)):
                node = queue.popleft()
                for neighbor in graph[node]:
                    in_degree[neighbor] -= 1
                    if in_degree[neighbor] == 0:
                        queue.append(neighbor)

        # Cycle detection
        if sum(len(g) for g in groups) != len(vertices):
            raise ValueError("Cycle detected! Cannot generate parallel groups.")

        return groups

    # TO-DO
    def exec_network(self,vertices,edges,tasks):
        groups = self.parallel_groups(vertices, edges)
        task_groups=[]
        for group in groups:
            tg=[]
            for t in group:
                tg.append(tasks[vertices.index(t)])
            task_groups.append(tg)
        print('task_groups:',task_groups)
        # Execute tasks
        results = self.execute_groups(task_groups, executor_type="thread", max_workers=10)

        
        return results
    
    def post_process(self):
        pass