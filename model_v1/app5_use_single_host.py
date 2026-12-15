

from LLMNetwork import LLMNetwork
from PromptNetwork import PromptNetwork


import csv 

csv_path='evaluation/datasets/TruthfulQA/TruthfulQA.csv'
import json
import os

if __name__=="__main__":
    index=-1
    pmt_net=PromptNetwork()
    llm_net=LLMNetwork()

    with open(csv_path, mode='r', newline='') as file:
        csv_dict_reader = csv.DictReader(file)
        for row in csv_dict_reader:
            index+=1
            if os.path.exists(f'/home/pi/Desktop/ansible_project/evaluation/datasets/TruthfulQA/output_app5_single_host/{index}.json'):
                continue
            # print(row) # Each row is a dictionary with header names as keys
            question=row['Question']
            print(row['Question']) # Access specific columns by header name
            answer = llm_net.get_model_result(0,'qwen2.5:0.5b',question)
            print(answer)
            print("=============================================")

            log_data={
                'question':question,
                "final_answers":answer
            }

            f_out=open(f'/home/pi/Desktop/ansible_project/evaluation/datasets/TruthfulQA/output_app5_single_host/{index}.json','w',encoding='utf-8')
            f_out.write(json.dumps(log_data))
            f_out.close()


