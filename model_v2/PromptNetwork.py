import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import openai  # or any LLM API
from LLMNetwork import LLMNetwork
from ollama import Client
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer, util
from typing import List, Tuple
import json
import re

def remove_numbering(text):
    # Remove leading numbers followed by a dot and space
    return re.sub(r'^\d+\.\s*', '', text)

class PromptNetwork:
    def __init__(self):
        # LLM client
        self.client = Client(host='http://192.168.1.229:11434')
        self.model='qwen2.5:0.5b'
        
        # Load a semantic embedding model (can be replaced with any BERT/LLM model)
        self.semantic_model = SentenceTransformer("/home/pi/Desktop/ansible_project/ollama/model/all-MiniLM-L6-v2")  # lightweight, good balance of speed and accuracy

    def update_llm(self,host,model):
        self.client = Client(host=host)
        self.model=model

    def get_model_result(self,input):
        response = self.client.chat(model=self.model, messages=[
        {
            'role': 'user',
            'content': input,
        },
        ],think = False)
        answer= response.message.content
        return answer

    # ========== Step 1. Extract Sub-questions ==========
    def extract_subquestions(self,question: str, context: str, abstract: str = None) -> List[str]:
        """
        Uses an LLM to extract logically ordered sub-questions from the input question and context.
        Returns a list of sub-questions.
        """
        prompt = f"""
        Given the main question: "{question}"
        Context: "{context}"
        Abstract: "{abstract if abstract else ''}"

        Task:
        1. Break down the main question into smaller logical sub-questions.
        2. Ensure sub-questions are sequential and dependency-aware.
        3. Output ONLY a numbered list of sub-questions.
        """
        
        # If using OpenAI GPT-4 / GPT-5 API
        '''
        response = openai.ChatCompletion.create(
            model="gpt-4o",  # or gpt-5 if available
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        '''
        
        output =self.get_model_result(input=prompt)
        sub_questions = [remove_numbering(q.strip(" .")) for q in output.split("\n") if q.strip()]
        return sub_questions


    # ========== Step 2. Build Logical Dependencies ==========
    def extract_dependencies(self,sub_questions: List[str]) -> List[Tuple[int, int]]:
        """
        Uses heuristics + LLM to infer dependencies between sub-questions.
        Returns a list of directed edges (from prerequisite to dependent).
        """
        # Ask LLM to analyze dependencies
        prompt = f"""
        Given these sub-questions:
        {chr(10).join([f"{i+1}. {q}" for i, q in enumerate(sub_questions)])}

        Task:
        1. Identify which sub-questions depend on others.
        2. Output ONLY pairs in the format: "from -> to".
        """
        
        output =self.get_model_result(input=prompt)
        edges = []
        for line in output.split("\n"):
            if "->" in line:
                try:
                    src, tgt = line.split("->")
                    edges.append((int(src.strip())-1, int(tgt.strip())-1))
                except:
                    continue
        return edges
    
        
    # ========== Step 1. Generate Embeddings ==========
    def get_embeddings(self,sub_questions: List[str]) -> np.ndarray:
        return self.semantic_model.encode(sub_questions, convert_to_tensor=True)

    # ========== Step 2. Compute Semantic Similarity ==========
    def compute_similarity(self,embeddings: np.ndarray) -> np.ndarray:
        return util.cos_sim(embeddings, embeddings).cpu().numpy()

    # ========== Step 3. Infer Dependencies ==========
    def infer_dependencies(self,sub_questions: List[str], similarity_matrix: np.ndarray, threshold: float = 0.65) -> List[Tuple[int, int]]:
        """
        Infer dependencies based on semantic similarity and question specificity.
        If no strong similarity, assume parallel execution.
        """
        edges = []
        edge_sims=[]
        n = len(sub_questions)
        
        # Heuristic: The broader (general) question becomes a prerequisite for more specific ones.
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                
                sim = similarity_matrix[i][j]
                if sim > threshold:
                    # If A is broader than B → A -> B
                    if len(sub_questions[i]) < len(sub_questions[j]):
                        edges.append((i, j))  # shorter (general) -> longer (specific)
                        
                    else:
                        edges.append((j, i))  # reverse direction if B is broader
                edge_sims.append((i,j,str(round(sim,4))))
                
        # Remove duplicate edges
        edges = list(set(edges))
        edge_sims=list(set(edge_sims))
        return edges,edge_sims


    # ========== Step 3. Build AOV Network ==========
    def build_aov_network(self,sub_questions: List[str], edges: List[Tuple[int, int]]) -> nx.DiGraph:
        """
        Build a directed acyclic graph (AOV network) for sub-questions.
        """
        G = nx.DiGraph()
        for i, q in enumerate(sub_questions):
            G.add_node(i, label=str(i))
        G.add_edges_from(edges)
        return G

    # ========== Step 4. Visualize ==========
    def visualize_aov_network(self,G: nx.DiGraph,output_path=None):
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

    # ========== Step 5. Main Pipeline ==========
    def generate_aov_LLM(self,question: str, context: str, abstract: str = None):
        # Step 1. Get sub-questions
        sub_questions = self.extract_subquestions(question, context, abstract)
        
        # Step 2. Get dependencies
        edges = self.extract_dependencies(sub_questions)
        
        # Step 3. Build network
        G = self.build_aov_network(sub_questions, edges)
        
        # Step 4. Visualize
        self.visualize_aov_network(G,output_path='split_LLM.png')
        
        return sub_questions, edges, G
    
    def generate_aov_semantics(self,sub_questions: List[str], threshold: float = 0.65):
        # Step 1. Embeddings
        embeddings = self.get_embeddings(sub_questions)
        
        # Step 2. Similarity matrix
        similarity_matrix = self.compute_similarity(embeddings)
        
        # Step 3. Infer dependencies
        edges,edge_sims = self.infer_dependencies(sub_questions, similarity_matrix, threshold)
        
        # Step 4. Build AOV network
        G = self.build_aov_network(sub_questions, edges)
        
        # Step 5. Visualize
        self.visualize_aov_network(G,output_path='split_semantics.png')
        
        return edges, G, edge_sims

# ========== Example Usage ==========
if __name__ == "__main__":

    question = "How can AI improve breast cancer diagnosis and prognosis?"
    context = "We have patient imaging data, genomic data, and clinical history..."
    abstract = "AI integrates multimodal data to improve early detection and recurrence prediction."

    prompt_net=PromptNetwork()
    print("----------------LLM models------------------------")
    # get sub question list basd on LLM and build AOV network by LLM
    sub_questions, llm_edges, G = prompt_net.generate_aov_LLM(question, context, abstract)
    print("Sub-questions by LLM:")
    for i, q in enumerate(sub_questions):
        print(f"{i}. {q}")
    print("Dependencies by LLM:")
    for edge in llm_edges:
        print(f"{edge[0]}  -->  {edge[1]}") 
    print()
    print("----------------semantic models------------------------")
    THRESHOLD=0.6
    # build AOV network based on semantci similarity
    edges, G, edge_sims = prompt_net.generate_aov_semantics(sub_questions, threshold=THRESHOLD)
    print("Dependencies by semantics:")
    for edge in edges:
        print(f"{edge[0]}  -->  {edge[1]}")

    # write analysis data to file
    data={
        'question':question,
        'context':context,
        'abstract':abstract,
        'sub_questions':sub_questions,
        'llm_edges':llm_edges,
        'edges':edges,
        'edge_sims':edge_sims,
        'threshold':THRESHOLD
    }
    f_out=open("ollama/model/output/graph.txt",'w',encoding='utf-8')
    f_out.write(json.dumps(data))
    f_out.close()

