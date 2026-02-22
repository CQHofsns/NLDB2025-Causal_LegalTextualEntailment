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

def get_prediction(finetune_weights, inference_data):
    results = []
    print("Loading base model...")
    base_model_name= "philschmid/flan-t5-xxl-sharded-fp16"
    base_tokenizer_name= "google/flan-t5-xxl"

    tokenizer= AutoTokenizer.from_pretrained(pretrained_model_name_or_path= base_tokenizer_name, cache_dir= "../.cache ")
    base_model= AutoModelForSeq2SeqLM.from_pretrained(pretrained_model_name_or_path= base_model_name, cache_dir= "../.cache")

    device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device= "cpu"

    print(f"Loading LoRA adapter from weight {finetune_weights}...")
    model= PeftModel.from_pretrained(base_model, finetune_weights)
    model.to(device)
    model.eval()
    max_token_length= 512

    batch_size = 2  # Reduce to smaller batches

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
    print(type(true_labels))
    print(type(results))

    del base_model
    del tokenizer
    del model

    return results, true_labels


## MAIN CODE:
print("Loading the data..")
inference_data_list= [
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R02_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R03_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R04_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R05_en.xml"
]

for inference_data_path in tqdm(inference_data_list):
    inference_data= xml_handler.load_samples(filexml= inference_data_path)

    LoRA_weight1= "./train_out/T5/1702_1056_T5-Seq2Seq/saved_model"
    LoRA_weight2= "./train_out/T5/2002_0922_T5-Seq2Seq/saved_model"
    LoRA_weight3= "./train_out/T5/2102_0658_T5-Seq2Seq/saved_model"

    result1, true_labels= get_prediction(finetune_weights= LoRA_weight1, inference_data= inference_data)
    result2,_= get_prediction(finetune_weights= LoRA_weight2, inference_data= inference_data)
    result3,_= get_prediction(finetune_weights= LoRA_weight3, inference_data= inference_data)

    print("Voting...")
    final_result= voter(
        result1= result1,
        result2= result2,
        result3= result3
    )

    print(final_result)
    print(true_labels)

    accuracy = np.mean(np.array(final_result) == np.array(true_labels))

    with open("./result_voter_best3_v2.txt", "a") as result_file:
        result_file.writelines(f"Correct answers for {inference_data_path.split('/')[-1].split('_')[1]}: {np.sum(np.array(final_result) == np.array(true_labels))}/{len(true_labels)}, Accuracy: {accuracy}\n")
    print(f"Correct answers for {inference_data_path.split('/')[-1].split('_')[1]}: {np.sum(np.array(final_result) == np.array(true_labels))}/{len(true_labels)}, Accuracy: {accuracy}")

    result_file.close()

with open("./result_voter_best3_v2.txt", "a") as result_file:
    result_file.writelines(f"{LoRA_weight1}\n{LoRA_weight2}\n{LoRA_weight3}")

