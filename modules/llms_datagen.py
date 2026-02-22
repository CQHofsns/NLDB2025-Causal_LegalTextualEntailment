import os
import json
import sys
import glob
import xml_handler
import pandas as pd
import regex as re

from tqdm import tqdm
from llm_model import Qwen_Model, LLaMa_Model, Gemma_Model, Mistral_Model

# if __name__== "__main__":
    # official_training_file_path= "../COLIEE2025statute_data-English/train/riteval_R03_en.xml"
    # official_evaluation_file_path= "../COLIEE2025statute_data-English/validation/*.xml"
    # official_output_path= "../COLIEE2025statute_data-English/llms_gen_data"

    # ## FOR DATA GENERATION
    # ### Load training XML file
    # print(f"--> Converting evaluation file...")
    # all_training_file_paths= glob.glob(f"{official_training_file_path}")
    # print(f"List of files: {all_training_file_paths}")
    # print(f"Total {len(all_training_file_paths)} files")
    # all_training_sample_list= list()
    # for training_file in all_training_file_paths:
    #     all_training_sample_list.append(xml_handler.load_samples(filexml= training_file))

    # ### Block xử lý data generation cho Qwen2-7B Model
    # model_type= "Qwen2-7B-Instruct"
    # failure_log_file = f"{official_output_path}/{model_type}_error_list.txt"
    # open(failure_log_file, 'w').close()

    # qwen_model= Qwen_Model(
    #     model_name= f"Qwen/{model_type}", 
    #     quantization= "full", 
    #     cache_dir= "../.cache", 
    #     temperature= 0.5, 
    #     max_tokens= 1024
    # )
    
    # print(f"Running Data Generation with {model_type} model...")       
    # qwen_training_data= {
    #     "sample_id": list(),
    #     "premise(s)": list(),
    #     "gt_hypotheis": list(),
    #     "gt_label": list(),
    #     "gen_hypothesis": list(),
    #     "gen_label": list(),
    #     "gen_explaination": list()
    # }

    # for sample in tqdm(all_training_sample_list):
    #     for instance in tqdm(sample, leave= False):
    #         max_retries = 1
    #         attempt = 0
    #         success = False
            
    #         while attempt < max_retries:
    #             try:
    #                 raw_qwen_answer= qwen_model.data_generation(
    #                     input_law= instance, 
    #                 )

    #                 qwen_answer= json.loads(raw_qwen_answer.split("\n\n")[0] if "\n\n" in raw_qwen_answer else raw_qwen_answer.split("\n")[0])

    #                 success= True
    #                 qwen_training_data["sample_id"].append(instance["index"])
    #                 qwen_training_data["premise(s)"].append(instance["result"])
    #                 qwen_training_data["gt_hypotheis"].append(instance["content"])
    #                 qwen_training_data["gt_label"].append(instance["label"])
    #                 qwen_training_data["gen_hypothesis"].append(qwen_answer[0])
    #                 qwen_training_data["gen_label"].append("N" if instance["label"]== "Y" else "Y")
    #                 qwen_training_data["gen_explaination"].append(qwen_answer[1])
    #                 break
    #             except Exception as e:
    #                 attempt += 1
    #                 print(f"! Attempt {attempt} failed for instance {instance['index']} with error: {e}. Retrying...")

    #         # Log failure after max retries
    #         if not success:
    #             qwen_training_data["sample_id"].append(instance["index"])
    #             qwen_training_data["premise(s)"].append(instance["result"])
    #             qwen_training_data["gt_hypotheis"].append(instance["content"])
    #             qwen_training_data["gt_label"].append(instance["label"])
    #             qwen_training_data["gen_hypothesis"].append(raw_qwen_answer)
    #             qwen_training_data["gen_label"].append("N" if instance["label"]== "Y" else "Y")
    #             qwen_training_data["gen_explaination"].append("None")
    #             print(raw_qwen_answer)
    #             with open(failure_log_file, 'a') as log_file:
    #                 log_file.write(f"Failed to extract at instance index: {instance['index']}\n")
    #             print(f"! Logged failure for instance {instance['index']} after {max_retries} attempts.")

    # print(f"Saving {model_type} training dataset")
    # qwen_training_df= pd.DataFrame(data= qwen_training_data)
    # qwen_training_df.to_csv(
    #     path_or_buf= f"{official_output_path}/training/new/{model_type}_training_dataset.csv",
    #     encoding= "utf-8",
    #     index= False
    # )

    # del qwen_model

    # ### Block xử lý data generation cho LlaMa3-8B Model
    # failure_log_file = f"{official_output_path}/LlaMa3-8B_error_list.txt"
    # open(failure_log_file, 'w').close()

    # llama_model= LLaMa_Model(
    #     model_name= "meta-llama/Meta-Llama-3-8B-Instruct", 
    #     quantization= "full", 
    #     cache_dir= "../.cache", 
    #     temperature= 0.3, 
    #     max_tokens= 1024
    # )
    
    # print("Running Data Generation with LlaMa3-8B model...")       
    # llama_training_data= {
    #     "sample_id": list(),
    #     "premise(s)": list(),
    #     "gt_hypotheis": list(),
    #     "gt_label": list(),
    #     "gen_hypothesis": list(),
    #     "gen_label": list(),
    #     "gen_explaination": list()
    # }

    # for sample in tqdm(all_training_sample_list):
    #     for instance in tqdm(sample, leave= False):
    #         max_retries = 5
    #         attempt = 0
    #         success = False
            
    #         while attempt < max_retries:
    #             try:
    #                 raw_llama_answer= llama_model.data_generation(
    #                     input_law= instance, 
    #                 )
    #                 # print(instance["label"])
    #                 # print(raw_llama_answer)
    #                 # print(repr(raw_llama_answer))
                    
    #                 llama_answer= json.loads(raw_llama_answer)

    #                 success= True
    #                 llama_training_data["sample_id"].append(instance["index"])
    #                 llama_training_data["premise(s)"].append(instance["result"])
    #                 llama_training_data["gt_hypotheis"].append(instance["content"])
    #                 llama_training_data["gt_label"].append(instance["label"])
    #                 llama_training_data["gen_hypothesis"].append(llama_answer["counterexample"])
    #                 llama_training_data["gen_label"].append("N" if instance["label"]== "Y" else "Y")
    #                 llama_training_data["gen_explaination"].append(llama_answer["explanation"])
    #                 break
    #             except Exception as e:
    #                 attempt += 1
    #                 print(f"! Attempt {attempt} failed for instance {instance['index']} with error: {e}. Retrying...")

    #         # Log failure after max retries
    #         if not success:
    #             print(repr(raw_llama_answer))
    #             llama_training_data["sample_id"].append(instance["index"])
    #             llama_training_data["premise(s)"].append(instance["result"])
    #             llama_training_data["gt_hypotheis"].append(instance["content"])
    #             llama_training_data["gt_label"].append(instance["label"])
    #             llama_training_data["gen_hypothesis"].append(f"Raw answer: \"{raw_llama_answer}\"")
    #             llama_training_data["gen_label"].append("N" if instance["label"]== "Y" else "Y")
    #             llama_training_data["gen_explaination"].append("None")
    #             #print(raw_llama_answer.split("\n\n")[0] if "\n\n" in raw_llama_answer else raw_llama_answer.split("\n")[0])
    #             with open(failure_log_file, 'a') as log_file:
    #                 log_file.write(f'***\nFailed to extract at instance index: {instance["index"]}\n---\n{instance["result"]}\n---\n{instance["content"]}\n---\n{raw_llama_answer}***\n')
    #             print(f"! Logged failure for instance {instance['index']} after {max_retries} attempts.")

    # print("Saving Llama3-8B training dataset")
    # print(len(llama_training_data["sample_id"]))
    # print(len(llama_training_data["premise(s)"]))
    # print(len(llama_training_data["gt_hypotheis"]))
    # print(len(llama_training_data["gt_label"]))
    # print(len(llama_training_data["gen_hypothesis"]))
    # print(len(llama_training_data["gen_label"]))
    # print(len(llama_training_data["gen_explaination"]))
    # llama_training_df= pd.DataFrame(data= llama_training_data)
    # llama_training_df.to_csv(
    #     path_or_buf= f"{official_output_path}/training/LlaMa3-8B_training_dataset.csv",
    #     encoding= "utf-8",
    #     index= False,
    # )

    # del llama_model


    # ### Block xử lý data generation cho Gemma2-9B Model
    # model_type= "gemma-2-9b-it"
    # failure_log_file = f"{official_output_path}/{model_type}_error_list.txt"
    # open(failure_log_file, 'w').close()

    # gemma_model= Gemma_Model(
    #     model_name= f"google/{model_type}", 
    #     quantization= "full", 
    #     cache_dir= "../.cache", 
    #     temperature= 0.5, 
    #     max_tokens= 1024
    # )
    
    # print(f"Running Data Generation with {model_type} model...")       
    # gemma_training_data= {
    #     "sample_id": list(),
    #     "premise(s)": list(),
    #     "gt_hypotheis": list(),
    #     "gt_label": list(),
    #     "gen_hypothesis": list(),
    #     "gen_label": list(),
    #     "gen_explaination": list()
    # }

    # for sample in tqdm(all_training_sample_list):
    #     for instance in tqdm(sample, leave= False):
    #         max_retries = 2
    #         attempt = 0
    #         success = False

    #         while attempt < max_retries:
    #             try:
    #                 raw_gemma_answer= gemma_model.data_generation(
    #                     input_law= instance, 
    #                 )

    #                 if model_type== "gemma-2-27b-it":
    #                     pattern= r"\[(.*?)\]"
    #                     match= re.search(pattern, raw_gemma_answer, re.DOTALL)
    #                     if match:
    #                         raw_gemma_answer= f"[{match.group(1)}]"
    #                     else:
    #                         raw_gemma_answer= raw_gemma_answer
    #                 # print(instance["label"])
    #                 # print(raw_llama_answer)
    #                 # print(repr(raw_llama_answer))

    #                 gemma_answer= json.loads(raw_gemma_answer)

    #                 success= True
    #                 gemma_training_data["sample_id"].append(instance["index"])
    #                 gemma_training_data["premise(s)"].append(instance["result"])
    #                 gemma_training_data["gt_hypotheis"].append(instance["content"])
    #                 gemma_training_data["gt_label"].append(instance["label"])
    #                 gemma_training_data["gen_hypothesis"].append(gemma_answer[0])
    #                 gemma_training_data["gen_label"].append("N" if instance["label"]== "Y" else "Y")
    #                 gemma_training_data["gen_explaination"].append(gemma_answer[1])
    #                 break
    #             except Exception as e:
    #                 attempt += 1
    #                 print(f"! Attempt {attempt} failed for instance {instance['index']} with error: {e}. Retrying...")

    #         # Log failure after max retries
    #         if not success:
    #             gemma_training_data["sample_id"].append(instance["index"])
    #             gemma_training_data["premise(s)"].append(instance["result"])
    #             gemma_training_data["gt_hypotheis"].append(instance["content"])
    #             gemma_training_data["gt_label"].append(instance["label"])
    #             gemma_training_data["gen_hypothesis"].append(raw_gemma_answer)
    #             gemma_training_data["gen_label"].append("N" if instance["label"]== "Y" else "Y")
    #             gemma_training_data["gen_explaination"].append("None")
    #             print(raw_gemma_answer)
    #             with open(failure_log_file, 'a') as log_file:
    #                 log_file.write(f'Failed to extract at instance index: {instance["index"]}\n---\n{instance["result"]}\n---\n{instance["content"]}\n---\n{raw_gemma_answer}')
    #             print(f"! Logged failure for instance {instance['index']} after {max_retries} attempts.")

    # print(f"Saving {model_type} training dataset")
    # gemma_training_df= pd.DataFrame(data= gemma_training_data)
    # gemma_training_df.to_csv(
    #     path_or_buf= f"{official_output_path}/training/new/{model_type}_training_dataset.csv",
    #     encoding= "utf-8",
    #     index= False
    # )

    # del gemma_model

    # ### Block xử lý data generation cho Mistral Model
    # model_type= "Mistral-7B-Instruct-v0.3"
    # failure_log_file = f"{official_output_path}/{model_type}_error_list.txt"
    # open(failure_log_file, 'w').close()

    # mistral_model= Mistral_Model(
    #     model_name= f"mistralai/{model_type}", 
    #     quantization= "full", 
    #     cache_dir= "../.cache", 
    #     temperature= 0.5, 
    #     max_tokens= 1024
    # )
    
    # print(f"Running Data Generation with {model_type} model...")       
    # mistral_training_data= {
    #     "sample_id": list(),
    #     "premise(s)": list(),
    #     "gt_hypotheis": list(),
    #     "gt_label": list(),
    #     "gen_hypothesis": list(),
    #     "gen_label": list(),
    #     "gen_explaination": list()
    # }

    # for sample in tqdm(all_training_sample_list):
    #     for instance in tqdm(sample, leave= False):
    #         max_retries = 2
    #         attempt = 0
    #         success = False

    #         while attempt < max_retries:
    #             try:
    #                 raw_mistral_answer= mistral_model.data_generation(
    #                     input_law= instance, 
    #                 )

    #                 # if model_type== "gemma-2-27b-it":
    #                 #     pattern= r"\[(.*?)\]"
    #                 #     match= re.search(pattern, raw_gemma_answer, re.DOTALL)
    #                 #     if match:
    #                 #         raw_gemma_answer= f"[{match.group(1)}]"
    #                 #     else:
    #                 #         raw_gemma_answer= raw_gemma_answer

    #                 # print(instance["label"])
    #                 # print(raw_llama_answer)
    #                 # print(repr(raw_llama_answer))

    #                 mistral_answer= json.loads(raw_mistral_answer)

    #                 success= True
    #                 mistral_training_data["sample_id"].append(instance["index"])
    #                 mistral_training_data["premise(s)"].append(instance["result"])
    #                 mistral_training_data["gt_hypotheis"].append(instance["content"])
    #                 mistral_training_data["gt_label"].append(instance["label"])
    #                 mistral_training_data["gen_hypothesis"].append(mistral_answer[0])
    #                 mistral_training_data["gen_label"].append("N" if instance["label"]== "Y" else "Y")
    #                 mistral_training_data["gen_explaination"].append(mistral_answer[1])
    #                 break
    #             except Exception as e:
    #                 attempt += 1
    #                 print(f"! Attempt {attempt} failed for instance {instance['index']} with error: {e}. Retrying...")

    #         # Log failure after max retries
    #         if not success:
    #             mistral_training_data["sample_id"].append(instance["index"])
    #             mistral_training_data["premise(s)"].append(instance["result"])
    #             mistral_training_data["gt_hypotheis"].append(instance["content"])
    #             mistral_training_data["gt_label"].append(instance["label"])
    #             mistral_training_data["gen_hypothesis"].append(raw_mistral_answer)
    #             mistral_training_data["gen_label"].append("N" if instance["label"]== "Y" else "Y")
    #             mistral_training_data["gen_explaination"].append("None")
    #             print(raw_mistral_answer)
    #             with open(failure_log_file, 'a') as log_file:
    #                 log_file.write(f'Failed to extract at instance index: {instance["index"]}\n---\n{instance["result"]}\n---\n{instance["content"]}\n---\n{raw_gemma_answer}')
    #             print(f"! Logged failure for instance {instance['index']} after {max_retries} attempts.")

    # print(f"Saving {model_type} training dataset")
    # mistral_training_df= pd.DataFrame(data= mistral_training_data)
    # mistral_training_df.to_csv(
    #     path_or_buf= f"{official_output_path}/training/{model_type}_training_dataset.csv",
    #     encoding= "utf-8",
    #     index= False
    # )

    # del mistral_model


    # ### Block load dataset của từng agent
    # agent1_df= pd.read_csv(
    #     filepath_or_buffer= "../COLIEE2025statute_data-English/llms_gen_data/training/new/Qwen2-7B-Instruct_training_dataset.csv",
    #     index_col= False,
    #     encoding= "utf-8"
    # )

    # agent2_df= pd.read_csv(
    #     filepath_or_buffer= "../COLIEE2025statute_data-English/llms_gen_data/training/new/gemma-2-9b-it_training_dataset.csv",
    #     index_col= False,
    #     encoding= "utf-8"
    # )

    # agent3_df= pd.read_csv(
    #     filepath_or_buffer= "../COLIEE2025statute_data-English/llms_gen_data/training/new/LlaMa3-8B_training_dataset.csv",
    #     index_col= False,
    #     encoding= "utf-8"
    # )

    # agent4_df= pd.read_csv(
    #     filepath_or_buffer= "../COLIEE2025statute_data-English/llms_gen_data/training/new/Qwen2-57B-A14B-Instruct_training_dataset.csv",
    #     index_col= False,
    #     encoding= "utf-8"
    # )

    # agent5_df= pd.read_csv(
    #     filepath_or_buffer= "../COLIEE2025statute_data-English/llms_gen_data/training/new/gemma-2-27b-it_training_dataset.csv",
    #     index_col= False,
    #     encoding= "utf-8"
    # )

    # ### Block xử lý data evaluation với Qwen2-72B-Instruct
    # failure_log_file = f"../COLIEE2025statute_data-English/llms_gen_data/training/Qwen2-72B_validation_error_list.txt"
    # open(failure_log_file, 'w').close()

    # qwen_model= Qwen_Model(
    #     model_name= "Qwen/Qwen2-72B-Instruct", 
    #     quantization= "4-bit", 
    #     cache_dir= "../.cache", 
    #     temperature= 0.5, 
    #     max_tokens= 512
    # )
    
    # print("Running Data Validation with Qwen2-72B model...")       
    # qwen_training_data= {
    #     "sample_id": list(),
    #     "premise(s)": list(),
    #     "gt_hypotheis": list(),
    #     "gt_label": list(),
    #     "chosen_agent": list(),
    #     "gen_hypothesis": list(),
    #     "gen_label": list(),
    #     "reviewer_explanation": list()
    # }

    # agent1_df= agent1_df[agent1_df["sample_id"]== "R03-23-U"]

    # for _, row in tqdm(agent1_df.iterrows(), total=agent1_df.shape[0], desc="Processing rows", unit="row"):
    #     original_label= row["gt_label"]
    #     target_label= row["gen_label"]
        
    #     agent1_hypothesis= row["gen_hypothesis"]
    #     agent1_explanation= row["gen_explaination"]
        
    #     agent2_hypothesis= agent2_df[agent2_df["sample_id"]== row["sample_id"]]["gen_hypothesis"].item()
    #     agent2_explanation= agent2_df[agent2_df["sample_id"]== row["sample_id"]]["gen_explaination"].item()
        
    #     agent3_hypothesis= agent3_df[agent3_df["sample_id"]== row["sample_id"]]["gen_hypothesis"].item()
    #     agent3_explanation= agent3_df[agent3_df["sample_id"]== row["sample_id"]]["gen_explaination"].item()
        
    #     agent4_hypothesis= agent4_df[agent4_df["sample_id"]== row["sample_id"]]["gen_hypothesis"].item()
    #     agent4_explanation= agent4_df[agent4_df["sample_id"]== row["sample_id"]]["gen_explaination"].item()
        
    #     agent5_hypothesis= agent5_df[agent5_df["sample_id"]== row["sample_id"]]["gen_hypothesis"].item()
    #     agent5_explanation= agent5_df[agent5_df["sample_id"]== row["sample_id"]]["gen_explaination"].item()

    #     premise= row["premise(s)"]
    #     original_hypothesis= row["gt_hypotheis"]

    #     raw_qwen_answer= ""

    #     try:
    #         raw_qwen_answer= qwen_model.data_evaluation(
    #             original_label,
    #             target_label,
    #             agent1_hypothesis,
    #             agent1_explanation,
    #             agent2_hypothesis,
    #             agent2_explanation,
    #             agent3_hypothesis,
    #             agent3_explanation,
    #             agent4_hypothesis,
    #             agent4_explanation,
    #             agent5_hypothesis,
    #             agent5_explanation,
    #             premise,
    #             original_hypothesis
    #         )

    #         qwen_answer= json.loads(raw_qwen_answer.strip())
    #         print(qwen_answer)
    #         exit()

    #         qwen_training_data["sample_id"].append(row["sample_id"])
    #         qwen_training_data["premise(s)"].append(premise)
    #         qwen_training_data["gt_hypotheis"].append(original_hypothesis)
    #         qwen_training_data["gt_label"].append(original_label)
    #         qwen_training_data["gen_label"].append(target_label)
    #         qwen_training_data["reviewer_explanation"].append(qwen_answer["explanation"])

    #         if qwen_answer["chosen_agent"].lower()== "agent a":
    #             qwen_training_data["chosen_agent"].append("Agent A")
    #             qwen_training_data["gen_hypothesis"].append(row["gen_hypothesis"])
    #         elif qwen_answer["chosen_agent"].lower()== "agent b":
    #             qwen_training_data["chosen_agent"].append("Agent B")
    #             qwen_training_data["gen_hypothesis"].append(agent2_df[agent2_df["sample_id"]== row["sample_id"]]["gen_hypothesis"].item())
    #         elif qwen_answer["chosen_agent"].lower()== "agent c":
    #             qwen_training_data["chosen_agent"].append("Agent C")
    #             qwen_training_data["gen_hypothesis"].append(agent3_df[agent3_df["sample_id"]== row["sample_id"]]["gen_hypothesis"].item())
    #         elif qwen_answer["chosen_agent"].lower()== "agent d":
    #             qwen_training_data["chosen_agent"].append("Agent D")
    #             qwen_training_data["gen_hypothesis"].append(agent4_df[agent4_df["sample_id"]== row["sample_id"]]["gen_hypothesis"].item())
    #         elif qwen_answer["chosen_agent"].lower()== "agent e":
    #             qwen_training_data["chosen_agent"].append("Agent E")
    #             qwen_training_data["gen_hypothesis"].append(agent5_df[agent5_df["sample_id"]== row["sample_id"]]["gen_hypothesis"].item())
    #         elif "none" in qwen_answer["chosen_agent"].lower():
    #             qwen_training_data["chosen_agent"].append("None")
    #             qwen_training_data["gen_hypothesis"].append(f"Model can not choose, reason: {raw_qwen_answer}")
    #         else:
    #             raise SystemError(f"The Reviewer does not choose the Agent in the correct way: {raw_qwen_answer}")

    #     except Exception as e:
    #         exc_type, exc_obj, exc_tb = sys.exc_info()
    #         fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
    #         print(exc_type, fname, exc_tb.tb_lineno)
    #         print(f"! Failed for instance {row['sample_id']} with error: {e}. Retrying...")

    #         qwen_training_data["sample_id"].append(row["sample_id"])
    #         qwen_training_data["premise(s)"].append(premise)
    #         qwen_training_data["gt_hypotheis"].append(original_hypothesis)
    #         qwen_training_data["gt_label"].append(original_label)
    #         qwen_training_data["gen_label"].append(target_label)
    #         qwen_training_data["chosen_agent"].append(raw_qwen_answer)
    #         qwen_training_data["gen_hypothesis"].append("None")
    #         qwen_training_data["reviewer_explanation"].append("None")
    #         with open(failure_log_file, 'a') as log_file:
    #             log_file.write(f"Failed to extract at instance index: {row['sample_id']}\nRaw Answer:\n{raw_qwen_answer}")
    #         print(f"! Logged failure for instance {row['sample_id']}")

    # print("Saving Qwen2-72B training dataset")
    # print(len(qwen_training_data["sample_id"]))
    # print(len(qwen_training_data["premise(s)"]))
    # print(len(qwen_training_data["gt_hypotheis"]))
    # print(len(qwen_training_data["gt_label"]))
    # print(len(qwen_training_data["chosen_agent"]))
    # print(len(qwen_training_data["gen_hypothesis"]))
    # print(len(qwen_training_data["gen_label"]))
    # print(len(qwen_training_data["reviewer_explanation"]))
    # print(len(qwen_training_data))
    # qwen_training_df= pd.DataFrame(data= qwen_training_data)
    # qwen_training_df.to_csv(
    #     path_or_buf= "../COLIEE2025statute_data-English/llms_gen_data/training/Qwen2-72B_evaluation_training_dataset_R03.csv",
    #     encoding= "utf-8",
    #     index= False
    # )

    # del qwen_model

    # ### Block xử lý data evaluation với LlaMa3-70B-Instruct
    # failure_log_file = f"../old_dataset/llms_data_generation/LlaMa3-70B_error_list.txt"
    # open(failure_log_file, 'w').close()

    # llama_model= LLaMa_Model(
    #     model_name= "meta-llama/Meta-Llama-3-70B-Instruct", 
    #     quantization= "4-bit", 
    #     cache_dir= "../.cache", 
    #     temperature= 0.5, 
    #     max_tokens= 512
    # )
    
    # print("Running Data Validation with LlaMa-70B model...")       
    # llama_training_data= {
    #     "sample_id": list(),
    #     "premise(s)": list(),
    #     "gt_hypotheis": list(),
    #     "gt_label": list(),
    #     "chosen_agent": list(),
    #     "gen_hypothesis": list(),
    #     "gen_label": list(),
    #     "reviewer_explanation": list()
    # }

    # for _, row in tqdm(agent1_df.iterrows(), total=agent1_df.shape[0], desc="Processing rows", unit="row"):
    #     original_label= row["gt_label"]
    #     target_label= row["gt_label"]
    #     agent1_hypothesis= row["gen_hypothesis"]
    #     agent1_explanation= row["gen_explaination"]
    #     agent2_hypothesis= agent2_df[agent2_df["sample_id"]== row["sample_id"]]["gen_hypothesis"]
    #     agent2_explanation= agent2_df[agent2_df["sample_id"]== row["sample_id"]]["gen_explaination"]
    #     agent3_hypothesis= agent3_df[agent3_df["sample_id"]== row["sample_id"]]["gen_hypothesis"]
    #     agent3_explanation= agent3_df[agent3_df["sample_id"]== row["sample_id"]]["gen_explaination"]

    #     premise= row["premise(s)"]
    #     original_hypothesis= row["gt_hypotheis"]

    #     max_retries = 5
    #     attempt = 0
    #     success = False
        
    #     while attempt < max_retries:
    #         try:
    #             raw_llama_model= llama_model.data_evaluation(
    #                 original_label,
    #                 target_label,
    #                 agent1_hypothesis,
    #                 agent1_explanation,
    #                 agent2_hypothesis,
    #                 agent2_explanation,
    #                 agent3_hypothesis,
    #                 agent3_explanation,
    #                 premise,
    #                 original_hypothesis
    #             )
    #             # print(instance["label"])
    #             # print(raw_qwen_answer)
    #             # print(repr(raw_qwen_answer))

    #             qwen_answer= json.loads(raw_llama_model.split("\n\n")[0] if "\n\n" in raw_llama_model else raw_llama_model.split("\n")[0])

    #             success= True
    #             llama_training_data["sample_id"].append(row["sample_id"])
    #             llama_training_data["premise(s)"].append(premise)
    #             llama_training_data["gt_hypotheis"].append(original_hypothesis)
    #             llama_training_data["gt_label"].append(original_label)
    #             llama_training_data["gen_label"].append(row["gen_label"])
    #             llama_training_data["reviewer_explanation"].append(qwen_answer[1])

    #             if qwen_answer[0].lower()== "agent 1":
    #                 llama_training_data["chosen_agent"].append(qwen_answer[0])
    #                 llama_training_data["gen_hypothesis"].append(row["gen_hypothesis"])
    #             elif qwen_answer[0].lower()== "agent 2":
    #                 llama_training_data["chosen_agent"].append(qwen_answer[0])
    #                 llama_training_data["gen_hypothesis"].append(agent2_df[agent2_df["sample_id"]== row["sample_id"]]["gen_hypothesis"])
    #             elif qwen_answer[0].lower()== "agent 3":
    #                 llama_training_data["chosen_agent"].append(qwen_answer[0])
    #                 llama_training_data["gen_hypothesis"].append(agent3_df[agent3_df["sample_id"]== row["sample_id"]]["gen_hypothesis"])
    #             elif "none" in qwen_answer[0].lower():
    #                 llama_training_data["chosen_agent"].append("None")
    #                 llama_training_data["gen_hypothesis"].append(f"Model can not choose, reason: {qwen_answer[0]}")
    #             else:
    #                 raise SystemError(f"The Reviewer does not choose the Agent in the correct way: {qwen_answer}")

    #             break
    #         except Exception as e:
    #             attempt += 1
    #             print(f"! Attempt {attempt} failed for instance {row['sample_id']} with error: {e}. Retrying...")

    #     # Log failure after max retries
    #     if not success:
    #         print(raw_llama_model)
    #         with open(failure_log_file, 'a') as log_file:
    #             log_file.write(f"Failed to extract at instance index: {row['sample_id']}\n")
    #         print(f"! Logged failure for instance {row['sample_id']} after {max_retries} attempts.")

    # print("Saving LlaMa3-70B training dataset")
    # print(len(llama_training_data["sample_id"]))
    # print(len(llama_training_data["premise(s)"]))
    # print(len(llama_training_data["gt_hypotheis"]))
    # print(len(llama_training_data["gt_label"]))
    # print(len(llama_training_data["chosen_agent"]))
    # print(len(llama_training_data["gen_hypothesis"]))
    # print(len(llama_training_data["gen_label"]))
    # print(len(llama_training_data["reviewer_explanation"]))
    # print(len(llama_training_data))
    # llama_training_df= pd.DataFrame(data= llama_training_data)
    # llama_training_df.to_csv(
    #     path_or_buf= "../old_dataset/llms_data_generation/training/LlaMa3-70B_evaluation_training_dataset.csv",
    #     encoding= "utf-8",
    #     index= False
    # )

    # del llama_model