import os
import sys
module_bridge_path= os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "modules"
    )
)

sys.path.append(module_bridge_path)
import xml_handler
import torch
import numpy as np

from tqdm import tqdm
from peft import PeftModel
from collections import Counter
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def voter(result1, result2, result3):
    most_voted_answer= [
        Counter(answer).most_common(1)[0][0]
        for answer in zip(result1, result2, result3)
    ]

    return most_voted_answer

def get_prediction(finetune_weights, inference_data, id):
    results = []
    print("Loading base model...")
    base_model_name= "philschmid/flan-t5-xxl-sharded-fp16"
    base_tokenizer_name= "google/flan-t5-xxl"

    tokenizer= AutoTokenizer.from_pretrained(pretrained_model_name_or_path= base_tokenizer_name, cache_dir= "../.cache ")
    base_model= AutoModelForSeq2SeqLM.from_pretrained(pretrained_model_name_or_path= base_model_name, cache_dir= "../.cache")

    device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device= "cpu"

    print(f"Loading LoRA adapter from weight {finetune_weights}...")
    model= PeftModel.from_pretrained(base_model, finetune_weights)
    model.to(device)
    model.eval()
    max_token_length= 512

    batch_size = 2  # Reduce to smaller batches

    print("Predicting...")
    for i in range(0, len(inference_data), batch_size):
        batch_data = inference_data[i:i+batch_size]
        if id== "P1":
            inputs = tokenizer(
                [f"Does the premise: \'{item['result']}\' support the hypothesis: \'{item['content']}\'? Answer with \'Yes\' or \'No\'." for item in batch_data],
                padding="max_length",
                truncation=True,
                max_length=max_token_length,
                return_tensors="pt"
            )
            inputs = {key: val.to(device) for key, val in inputs.items()}
        elif id== "TP":
            inputs = tokenizer(
                [f"{item['result']}\nQuestion: {item['content']} True or False?" for item in batch_data],
                padding="max_length",
                truncation=True,
                max_length=max_token_length,
                return_tensors="pt"
            )
            inputs = {key: val.to(device) for key, val in inputs.items()}
        elif id== "P2":
            inputs = tokenizer(
                [f"{item['result']}\nQuestion: {item['content']}? Answer with Yes or No." for item in batch_data],
                padding="max_length",
                truncation=True,
                max_length=max_token_length,
                return_tensors="pt"
            )
            inputs = {key: val.to(device) for key, val in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens= 5
            )

            decoded_output= [tokenizer.decode(out, skip_special_tokens= True) for out in outputs]
            results.extend(decoded_output)

    mapping_label={"Y": "Yes", "N": "No"}
    true_labels = [mapping_label[item["label"]] for item in inference_data]
    # print(results)
    if id== "TP":
        convert_results= ["Yes" if x== "True" or x== "Yes" else "No" for x in results]
        results= convert_results
    # print(true_labels)
    # print(results)

    accuracy = np.mean(np.array(results) == np.array(true_labels))

    print(f"Correct answers for {eval_file_index}: {np.sum(np.array(results) == np.array(true_labels))}/{len(true_labels)}, Accuracy: {accuracy}")

    del base_model
    del tokenizer
    del model

    return results, true_labels


## MAIN CODE:
print("Loading the data..")
inference_data_list= [
    # "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R02_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R03_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R04_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R05_en.xml",
    # "../COLIEE2025statute_data-English/unseen_evaluation/TestData_R06_en.xml"
]

for inference_data_path in tqdm(inference_data_list):
    eval_file_index= inference_data_path.split('/')[-1].split('_')[1]
    run_id= 3
    run_name= f"CAPTAIN{run_id}"
    run_tag= f"CAPTAIN-H{run_id}"

    inference_data= xml_handler.load_samples(filexml= inference_data_path)

    LoRA_weight1= "./train_out/1403_1958_T5-Seq2Seq/saved_model"
    LoRA_weight2= "./train_out/1403_1142_T5-Seq2Seq/saved_model"
    LoRA_weight3= "./train_out/1403_1144_T5-Seq2Seq/saved_model"

    result1, true_labels= get_prediction(finetune_weights= LoRA_weight1, inference_data= inference_data, id= "TP")
    result2,_= get_prediction(finetune_weights= LoRA_weight2, inference_data= inference_data, id= "P2")
    result3,_= get_prediction(finetune_weights= LoRA_weight3, inference_data= inference_data, id= "P2")

    print("Voting...")
    final_result= voter(
        result1= result1,
        result2= result2,
        result3= result3
    )

    print("*"*10)
    print(f"Prediction:\n{final_result}")
    if eval_file_index!= "R06":
        print(f"Labels:\n{true_labels}")
        print("*"*10)
        accuracy = np.mean(np.array(final_result) == np.array(true_labels))

        with open(f"./result_voter_best3_Submission{run_id}.txt", "a") as result_file:
            result_file.writelines(f"Correct answers for {inference_data_path.split('/')[-1].split('_')[1]}: {np.sum(np.array(final_result) == np.array(true_labels))}/{len(true_labels)}, Accuracy: {accuracy}\n")
        print(f"Correct answers for {inference_data_path.split('/')[-1].split('_')[1]}: {np.sum(np.array(final_result) == np.array(true_labels))}/{len(true_labels)}, Accuracy: {accuracy}")

    # # Write to submission file:
    # if len(final_result)== len(inference_data):
    #     with open(file= f"./submission/{eval_file_index}.task4.{run_name}", mode= "a+") as submission_file:
    #         for i in range(len(final_result)):
    #             reform_answer= "Y" if final_result[i]== "Yes" or final_result[i]== "True" else "N"
    #             submission_file.write(f"{inference_data[i]['index']} {reform_answer} CAPTAIN\n")

    # submission_file.close()
    

with open(f"./result_voter_best3_Submission{run_id}.txt", "a") as result_file:
    result_file.writelines(f"{LoRA_weight1}\n{LoRA_weight2}\n{LoRA_weight3}")
result_file.close()
