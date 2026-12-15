# ollama/model_v2/dependency_benchmark.py
from typing import List, Dict, Any

def get_annotated_dependency_benchmark() -> List[Dict[str, Any]]:
    """
    20 curated multi-topology benchmark cases with gold sub-questions,
    gold directed dependency edges (0-indexed), and ground-truth final answers.
    Topologies:
    - parallel_sibling: High semantic similarity, ZERO dependencies
    - sequential_chain: Low semantic similarity, STRICT multi-hop dependencies
    - diamond_dag: Mixed parallel branches converging into a synthesis node
    - length_inversion: Long prerequisite -> Short dependent (breaks len(i) < len(j))
    """
    return [
        # --- 1. Parallel Sibling Queries (High Sim, 0 Edges) ---
        {
            "id": "P1", "topology": "parallel_sibling",
            "question": "Compare the causes, symptoms, and treatments of Type 1 diabetes.",
            "sub_questions": [
                "What are the primary causes of Type 1 diabetes?",
                "What are the common symptoms of Type 1 diabetes?",
                "What are the standard medical treatments for Type 1 diabetes?"
            ],
            "gold_edges": [],
            "gold_answer": "autoimmune destruction of beta cells, excessive thirst, frequent urination, weight loss, insulin therapy, blood glucose monitoring"
        },
        {
            "id": "P2", "topology": "parallel_sibling",
            "question": "How does AI assist in mammography, ultrasound, and MRI for breast cancer detection?",
            "sub_questions": [
                "How does AI assist in mammography image analysis for breast cancer?",
                "How does AI assist in ultrasound image analysis for breast cancer?",
                "How does AI assist in MRI image analysis for breast cancer?"
            ],
            "gold_edges": [],
            "gold_answer": "lesion detection, microcalcification screening, segmentation, tumor boundary classification, reducing false positives"
        },
        {
            "id": "P3", "topology": "parallel_sibling",
            "question": "What are the advantages and disadvantages of lithium-ion batteries and solid-state batteries?",
            "sub_questions": [
                "What are the advantages and disadvantages of lithium-ion batteries?",
                "What are the advantages and disadvantages of solid-state batteries?"
            ],
            "gold_edges": [],
            "gold_answer": "energy density, cost, thermal runaway, flammability, cycle life, manufacturing complexity"
        },
        {
            "id": "P4", "topology": "parallel_sibling",
            "question": "Summarize the roles of TCP, UDP, and HTTP in computer networking.",
            "sub_questions": [
                "What is the role of TCP in computer networking?",
                "What is the role of UDP in computer networking?",
                "What is the role of HTTP in computer networking?"
            ],
            "gold_edges": [],
            "gold_answer": "reliable connection-oriented delivery, low-latency connectionless datagrams, application-layer web transfer"
        },
        {
            "id": "P5", "topology": "parallel_sibling",
            "question": "Explain how solar, wind, and hydroelectric power generate electricity.",
            "sub_questions": [
                "How does solar power generate electricity?",
                "How does wind power generate electricity?",
                "How does hydroelectric power generate electricity?"
            ],
            "gold_edges": [],
            "gold_answer": "photovoltaic cells, wind turbines, rotating generators, falling water turbines"
        },

        # --- 2. Sequential Multi-Hop Bridge Queries (Low Sim, Strict Chain Edges) ---
        {
            "id": "S1", "topology": "sequential_chain",
            "question": "Who created the Python programming language, and in what country was he born?",
            "sub_questions": [
                "Who created the Python programming language?",
                "In what country was that person born?"
            ],
            "gold_edges": [(0, 1)],
            "gold_answer": "Guido van Rossum, Netherlands, Haarlem"
        },
        {
            "id": "S2", "topology": "sequential_chain",
            "question": "What is the capital city of the country where the Eiffel Tower is located, and what river flows through that city?",
            "sub_questions": [
                "In which country is the Eiffel Tower located?",
                "What is the capital city of that country?",
                "What major river flows through that city?"
            ],
            "gold_edges": [(0, 1), (1, 2)],
            "gold_answer": "France, Paris, Seine"
        },
        {
            "id": "S3", "topology": "sequential_chain",
            "question": "Who won the 1921 Nobel Prize in Physics, and what famous theory of gravity did he publish in 1915?",
            "sub_questions": [
                "Who won the 1921 Nobel Prize in Physics?",
                "What theory of gravity did he publish in 1915?"
            ],
            "gold_edges": [(0, 1)],
            "gold_answer": "Albert Einstein, general relativity"
        },
        {
            "id": "S4", "topology": "sequential_chain",
            "question": "Which company developed the Transformer architecture in 2017, and what is the name of its parent holding company?",
            "sub_questions": [
                "Which company published the 2017 paper introducing the Transformer architecture?",
                "What is the parent holding company of that organization?"
            ],
            "gold_edges": [(0, 1)],
            "gold_answer": "Google, Alphabet"
        },
        {
            "id": "S5", "topology": "sequential_chain",
            "question": "What chemical element has atomic number 79, and what is its standard Latin-derived chemical symbol?",
            "sub_questions": [
                "Which chemical element has atomic number 79?",
                "What is the chemical symbol of that element?"
            ],
            "gold_edges": [(0, 1)],
            "gold_answer": "Gold, Au"
        },

        # --- 3. Diamond / Mixed DAGs (Parallel Branches -> Dependent Synthesis) ---
        {
            "id": "D1", "topology": "diamond_dag",
            "question": "How do CNNs and Transformers differ in image processing, and based on both, which suits edge devices better?",
            "sub_questions": [
                "How do Convolutional Neural Networks process images and what is their computational cost?",
                "How do Vision Transformers process images and what is their computational cost?",
                "Based on both architectures above, which is better suited for resource-constrained edge devices?"
            ],
            "gold_edges": [(0, 2), (1, 2)],
            "gold_answer": "local receptive fields, self-attention, quadratic complexity, CNNs lower memory and FLOPs on edge devices"
        },
        {
            "id": "D2", "topology": "diamond_dag",
            "question": "What are the freezing point of water and boiling point of ethanol in Celsius, and which is higher?",
            "sub_questions": [
                "What is the freezing point of water in degrees Celsius?",
                "What is the boiling point of ethanol in degrees Celsius?",
                "Comparing those two values, which temperature is higher?"
            ],
            "gold_edges": [(0, 2), (1, 2)],
            "gold_answer": "0, 78, ethanol boiling point is higher"
        },
        {
            "id": "D3", "topology": "diamond_dag",
            "question": "What are the main functions of RAM and SSD storage, and how do both affect LLM inference speed?",
            "sub_questions": [
                "What is the main function and bandwidth characteristic of RAM?",
                "What is the main function and speed characteristic of SSD storage?",
                "How do both components affect LLM loading and token generation speed?"
            ],
            "gold_edges": [(0, 2), (1, 2)],
            "gold_answer": "RAM holds weights during token generation, SSD determines initial model load latency"
        },
        {
            "id": "D4", "topology": "diamond_dag",
            "question": "What is the population of Tokyo and London, and which city has the larger population?",
            "sub_questions": [
                "What is the approximate population of Tokyo?",
                "What is the approximate population of London?",
                "Comparing both populations, which city is larger?"
            ],
            "gold_edges": [(0, 2), (1, 2)],
            "gold_answer": "Tokyo, 14 million, 37 million, 9 million, Tokyo is larger"
        },

        # --- 4. Length-Inversion Cases (Long Prerequisite -> Very Short Dependent) ---
        {
            "id": "L1", "topology": "length_inversion",
            "question": "Which British mathematician led the Hut 8 cryptanalysis team at Bletchley Park during World War II, and when was he born?",
            "sub_questions": [
                "Which British mathematician led the Hut 8 cryptanalysis team at Bletchley Park during World War II?",
                "When was he born?"
            ],
            "gold_edges": [(0, 1)],
            "gold_answer": "Alan Turing, 1912"
        },
        {
            "id": "L2", "topology": "length_inversion",
            "question": "Which Renaissance artist painted the Sistine Chapel ceiling and sculpted David, and in which city did he die?",
            "sub_questions": [
                "Which Italian Renaissance artist painted the Sistine Chapel ceiling and sculpted the marble statue of David?",
                "Where did he die?"
            ],
            "gold_edges": [(0, 1)],
            "gold_answer": "Michelangelo, Rome"
        },
        {
            "id": "L3", "topology": "length_inversion",
            "question": "Which spacecraft launched in 1977 became the first human-made object to enter interstellar space, and who built it?",
            "sub_questions": [
                "Which NASA spacecraft launched in 1977 became the first human-made object to enter interstellar space?",
                "Which lab built it?"
            ],
            "gold_edges": [(0, 1)],
            "gold_answer": "Voyager 1, Jet Propulsion Laboratory, JPL"
        },
        {
            "id": "L4", "topology": "length_inversion",
            "question": "Which Scottish scientist discovered penicillin by observing mold inhibiting Staphylococcus bacteria in 1928, and what prize did he win?",
            "sub_questions": [
                "Which Scottish bacteriologist discovered penicillin in 1928 by observing Penicillium mold inhibiting bacteria?",
                "What prize did he win?"
            ],
            "gold_edges": [(0, 1)],
            "gold_answer": "Alexander Fleming, Nobel Prize"
        },
    ]