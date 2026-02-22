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

from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print("Loading base model...")
base_model_name= "philschmid/flan-t5-xxl-sharded-fp16"
base_tokenizer_name= "google/flan-t5-xxl"
finetuned_weights= "./train_out/1403_1758_T5-Seq2Seq/saved_model"
tokenizer= AutoTokenizer.from_pretrained(pretrained_model_name_or_path= base_tokenizer_name, cache_dir= "../.cache ")
base_model= AutoModelForSeq2SeqLM.from_pretrained(pretrained_model_name_or_path= base_model_name, cache_dir= "../.cache")
device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
#device= "cpu"

print(f"Loading LoRA adapter from weight {finetuned_weights}...")
model= PeftModel.from_pretrained(base_model, finetuned_weights)
model.to(device)
model.eval()
max_token_length= 512

batch_size = 2  # Reduce to smaller batches

print("Loading the data..")
inference_data_list= [
    # "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R02_en.xml",
     "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R03_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R04_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R05_en.xml",
    # "../COLIEE2025statute_data-English/unseen_evaluation/TestData_R06_en.xml"
]

for inference_data_path in inference_data_list:
    eval_file_index= inference_data_path.split('/')[-1].split('_')[1]
    run_id= 1
    run_name= f"CAPTAIN{run_id}"
    run_tag= f"CAPTAIN-H{run_id}"

    results = []
    inference_data= xml_handler.load_samples(filexml= inference_data_path)

    print("Predicting...")
    for i in range(0, len(inference_data), batch_size):
        batch_data = inference_data[i:i+batch_size]
        # inputs = tokenizer(
        #     [f"Does the premise: \'{item['result']}\' support the hypothesis: \'{item['content']}\'? Answer with \'Yes\' or \'No\'." for item in batch_data],
        #     padding="max_length",
        #     truncation=True,
        #     max_length=max_token_length,
        #     return_tensors="pt"
        # )
        # inputs = tokenizer(
        #     [f"{item['result']}\nQuestion: {item['content']} True or False?" for item in batch_data],
        #     padding="max_length",
        #     truncation=True,
        #     max_length=max_token_length,
        #     return_tensors="pt"
        # )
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

    if eval_file_index!= "R06":
        mapping_label={"Y": "Yes", "N": "No"}
        true_labels = [mapping_label[item["label"]] for item in inference_data]
        convert_results= ["Yes" if x== "True" or x== "Yes" else "No" for x in results]
        results= convert_results
        print(true_labels)
        print(results)
        accuracy = np.mean(np.array(results) == np.array(true_labels))

        print(f"Correct answers for {eval_file_index}: {np.sum(np.array(results) == np.array(true_labels))}/{len(true_labels)}, Accuracy: {accuracy}")

    # # Write to submission file:
    # if len(results)== len(inference_data):
    #     with open(file= f"./submission/{eval_file_index}.task4.{run_name}", mode= "a+") as submission_file:
    #         for i in range(len(results)):
    #             reform_answer= "Y" if results[i]== "Yes" or results[i]== "True" else "N"
    #             submission_file.write(f"{inference_data[i]['index']} {reform_answer} CAPTAIN\n")

    # submission_file.close()