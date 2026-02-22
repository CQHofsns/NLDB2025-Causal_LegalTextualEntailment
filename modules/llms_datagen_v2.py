import os
import json
import sys
import glob
import xml_handler
import pandas as pd
import regex as re
import time

from pynvml import *
from tqdm import tqdm
from llm_model import Qwen_Model

def print_gpu_ultilization():
    nvmlInit()
    handle= nvmlDeviceGetHandleByIndex(0)
    info= nvmlDeviceGetMemoryInfo(handle= handle)
    print(f"--> GPU memeory occupied: {info.used//1024**2} MB\n")

if __name__== "__main__":
    official_training_file_path= "../COLIEE2025statute_data-English/train/*.xml"
    official_evaluation_file_path= "../COLIEE2025statute_data-English/unseen_evaluation/*.xml"
    official_output_path= "../COLIEE2025statute_data-English/llms_gen_data"

    ### Block xử lý data generation cho Qwen2-7B Model
    model_type= "Qwen2-72B-Instruct"
    # model_type= "Qwen2-57B-A14B-Instruct"
    failure_log_file = f"{official_output_path}/{model_type}_error_list.txt"
    open(failure_log_file, 'w').close()

    print_gpu_ultilization()
    qwen_model= Qwen_Model(
        model_name= f"Qwen/{model_type}", 
        quantization= "4-bit", 
        cache_dir= "../.cache", 
        temperature= 0.5, 
        max_tokens= 2048
    )
    print_gpu_ultilization()
    
    print(f"Running Data Generation with {model_type} model...")       

    ## FOR DATA GENERATION
    ### Load training XML file
    print(f"--> Converting evaluation file...")
    all_training_file_paths= glob.glob(f"{official_training_file_path}")
    print(f"List of files: {all_training_file_paths}")
    print(f"Total {len(all_training_file_paths)} files")
    all_training_sample_list= list()
    # all_training_file_paths= [
    #     '../COLIEE2025statute_data-English/train/riteval_H18_en.xml', 
    #     '../COLIEE2025statute_data-English/train/riteval_H30_en.xml', 
    #     '../COLIEE2025statute_data-English/train/riteval_H21_en.xml', 
    #     '../COLIEE2025statute_data-English/train/riteval_H24_en.xml'
    # ]
    for training_file in all_training_file_paths:
        print(f"Processing file {training_file}...")
        file_index= training_file.split("/")[-1].split("_")[1]
        # all_training_sample_list.append(xml_handler.load_samples(filexml= training_file))
        training_sample= xml_handler.load_samples(filexml= training_file)

        qwen_training_data= {
            "sample_id": list(),
            "premise(s)": list(),
            "gt_hypotheis": list(),
            "gt_label": list(),
            "causal_conditions": list(),
            "gen_hypothesis": list(),
            "gen_explanation": list(),
            "gen_label": list()
        }

        for instance in tqdm(training_sample):
            # if instance["index"]!= "H27-35-A":
            #     continue
            max_retries = 3
            attempt = 0
            success = False
            
            while attempt < max_retries:
                try:
                    # print(instance["result"])
                    # Stage 1: Causal Relationship condition extraction
                    step1_raw_answer= qwen_model.causal_condition_extraction(
                        premise= instance["result"], 
                    )
                    # print(repr(step1_raw_answer))

                    step1_answer= json.loads(step1_raw_answer)
                    # print(step1_answer)

                    # Stage 2: Data generation based on causal relationship condition
                    step2_raw_answer= qwen_model.data_generation_v2(json_law_condition= step1_answer)

                    step2_answer= json.loads(step2_raw_answer)
                    # print(step2_answer)
                    # exit()

                    success= True
                    for label in step2_answer:
                        qwen_training_data["sample_id"].append(instance["index"])
                        qwen_training_data["premise(s)"].append(instance["result"])
                        qwen_training_data["gt_hypotheis"].append(instance["content"])
                        qwen_training_data["gt_label"].append(instance["label"])
                        qwen_training_data["causal_conditions"].append(step1_answer)
                        qwen_training_data["gen_hypothesis"].append(step2_answer[label]["sentence"])
                        qwen_training_data["gen_explanation"].append(step2_answer[label]["explanation"])
                        qwen_training_data["gen_label"].append("Y" if label== "entailed_example" else "N")
                    break
                except Exception as e:
                    attempt += 1
                    print(f"! Attempt {attempt} failed for instance {instance['index']} with error: {e}. Retrying...")
                    # exit()

            # Log failure after max retries
            if not success:
                with open(failure_log_file, 'a') as log_file:
                    log_file.write(f"Failed to extract at instance index: {instance['index']}\n")
                print(f"! Logged failure for instance {instance['index']} after {max_retries} attempts.")

        print(f"Saving {model_type} - {file_index} training dataset")
        qwen_training_df= pd.DataFrame(data= qwen_training_data)
        qwen_training_df.to_csv(
            path_or_buf= f"{official_output_path}/data_generation/{model_type}_{file_index}_training_dataset_v2.csv",
            encoding= "utf-8",
            index= False
        )

    del qwen_model