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

def support_article_retriever(data, output_name):
    reference_context= list()
    for _, instance in tqdm(data.iterrows(), total= data.shape[0]):
        support_text= "-----\nSupport context\n"
        mention_articles= instance["mentioned_article"]
        # print(mention_articles)
        mention_articles_list= json.loads(mention_articles)
        for article in mention_articles_list:
            if article!= "None":
                article_id= article.replace("Article ", "").strip()
                support_text+= f"Article {article_id}\n"
                # print(article_id)
                # print(data[data["article_id"]== article_id]["content"].values)
                if data[data["article_id"]== article_id]["content"].values!= None:
                    support_text+= data[data["article_id"]== article_id]["content"].values[0]+ "\n"
                else:
                    support_text= "None"
            elif article== "None":
                support_text= "None"

        support_text= support_text+"-----\n" if support_text!= "None" else support_text
        # print(support_text)
        reference_context.append(support_text)

    data["support_context"]= reference_context

    data.to_csv(
        path_or_buf= f"../COLIEE2025statute_data-English/article_data/{output_name}",
        encoding= "utf-8",
        index= False
    )

def print_gpu_ultilization():
    nvmlInit()
    handle= nvmlDeviceGetHandleByIndex(0)
    info= nvmlDeviceGetMemoryInfo(handle= handle)
    print(f"--> GPU memeory occupied: {info.used//1024**2} MB\n")

if __name__== "__main__":
    # print_gpu_ultilization()
    # print("Preparing the dataset...")
    # raw_dataset= pd.read_csv(
    #     filepath_or_buffer= "../COLIEE2025statute_data-English/article_data/all_article.csv",
    #     encoding= "utf-8",
    #     index_col= False
    # )
    # support_article_retriever(data= raw_dataset, output_name= "all_article_support.csv")
    official_training_file_path= "../COLIEE2025statute_data-English/article_data/all_article_support.csv"
    official_output_path= "../COLIEE2025statute_data-English/llms_gen_data"

    ### Block xử lý data generation cho Qwen2-7B Model
    model_type= "Qwen2-72B-Instruct"
    # model_type= "Qwen2-57B-A14B-Instruct"
    failure_log_file = f"{official_output_path}/{model_type}_error_list.txt"
    open(failure_log_file, 'w').close()

    # print_gpu_ultilization()
    qwen_model= Qwen_Model(
        model_name= f"Qwen/{model_type}", 
        quantization= "4-bit", 
        cache_dir= "../.cache", 
        temperature= 0.5, 
        max_tokens= 2048
    )
    # print_gpu_ultilization()
    
    print(f"Running Data Analysis with {model_type} model...")       

    ## FOR DATA GENERATION
    ### Load training XML file
    print(f"--> Reading the file(s)...")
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
        data= pd.read_csv(
            filepath_or_buffer= training_file,
            index_col= False,
            encoding= "utf-8"
        )

        qwen_training_data= {
            "sample_id": list(),
            "premise(s)": list(),
            "causal_conditions": list(),
            "gen_hypothesis": list(),
            "gen_label": list()
        }

        # failed_list= list()
        # with open(f"{official_output_path}/{model_type}_error_list_original.txt") as failed_data:
        #     raw_message_list= failed_data.readlines()
            
        # for item in raw_message_list:
        #     failed_list.append(item.replace("Failed to extract at instance index: ", "").replace("\n", ""))

        # print(f"Failed list\n{failed_list}")
        for _, instance in tqdm(data.iterrows(), total= data.shape[0]):
            if str(instance["article_id"])== "465-6":
                # if instance["index"]!= "H27-35-A":
                #     continue
                max_retries = 3
                attempt = 0
                success = False
                
                while attempt < max_retries:
                    try:
                        # Support article retriver

                        # print(instance["result"])
                        # Stage 1: Causal Relationship condition extraction
                        target_article= f"Article {instance['article_id']}\n{instance['content']}"
                        support_article= f"{instance['support_context']}" if instance["support_context"]!= None else ""
                        
                        support_summarization= qwen_model.support_summarization(support_context= target_article)
                        
                        step1_raw_answer= qwen_model.causal_condition_extraction(
                            target_article= support_summarization,
                            support_article= "" 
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
                            qwen_training_data["sample_id"].append(instance["article_id"])
                            qwen_training_data["premise(s)"].append(instance["content"])
                            qwen_training_data["causal_conditions"].append(step1_answer)
                            qwen_training_data["gen_hypothesis"].append(step2_answer[label])
                            qwen_training_data["gen_label"].append("N" if "not" in label else "Y")
                        break
                    except Exception as e:
                        attempt += 1
                        print(f"! Attempt {attempt} failed for instance {instance['article_id']} with error: {e}. Retrying...")
                        # exit()

                # Log failure after max retries
                if not success:
                    with open(failure_log_file, 'a') as log_file:
                        log_file.write(f"Failed to extract at instance index: {instance['article_id']}\n")
                    print(f"! Logged failure for instance {instance['article_id']} after {max_retries} attempts.")

        print(f"Saving {model_type} training dataset")
        qwen_training_df= pd.DataFrame(data= qwen_training_data)
        qwen_training_df.to_csv(
            path_or_buf= f"{official_output_path}/data_generation/{model_type}_training_dataset_article.csv",
            encoding= "utf-8",
            index= False
        )

    del qwen_model