import json
import torch
import random
import tqdm
import numpy as np

import os
import sys
module_bridge_path= os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "modules"
    )
)

sys.path.append(module_bridge_path)
import xml_handler

from pynvml import *
from peft import PeftModel
from transformers import set_seed, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def print_gpu_ultilization():
    nvmlInit()
    handle= nvmlDeviceGetHandleByIndex(0)
    info= nvmlDeviceGetMemoryInfo(handle= handle)
    print(f"--> GPU memeory occupied: {info.used//1024**2} MB\n")

def set_seed_value(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic= True
    torch.backends.cudnn.benchmark= False
    set_seed(value)

set_seed_value(value= 42)

print("Loading base LLM model...")
version= "2202_1801"
finetuned_weights= f"./train_out/LLMs/{version}_Llama_8B_SFT"

with open(f"{finetuned_weights}/hyperparameters.json", encoding= "utf-8") as hyperparams:
    hyper_data= json.load(hyperparams)

model_name= hyper_data["model_name"]
max_token_length= hyper_data["max_source_length"]

tokenizer= AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path= model_name,
    cache_dir= "../.cache"
)
# Quantization
q_config= BitsAndBytesConfig(
    load_in_8bit= True
)
base_model= AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path= model_name,
    cache_dir= "../.cache",
    quantization_config= q_config,
    torch_dtype= "auto"
)
print_gpu_ultilization()

print("Loading LoRA adapter...")
device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
model= PeftModel.from_pretrained(base_model, f"{finetuned_weights}/save_model")
model.to(device)
model.eval()

inference_data_list= [
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R02_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R03_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R04_en.xml",
    "../COLIEE2025statute_data-English/unseen_evaluation/riteval_R05_en.xml"
]

for inference_data_path in inference_data_list:
    results = []
    inference_data= xml_handler.load_samples(filexml= inference_data_path)

    print("Predicting...")
    for data in tqdm.tqdm(inference_data):
        if "gemma" in model_name.lower():
            messages = [
                {"role": "user", "content": f"Given the following premise:\n{data['result']}\nQuestion: {data['content']}. Yes or No?"}
            ]

            # messages = [
            #     {"role": "user", "content": f"Does the premise: \'{data['result']}\' support the hypothesis: \'{data['content']}\'? Answer with \'Yes\' or \'No\'."}
            # ]
        else:
            messages = [
                {"role": "system", "content": "You are an AI assistant helping with legal reasoning."},
                {"role": "user", "content": f"Given the following premise:\n{data['result']}\nQuestion: {data['content']}. Yes or No?"}
            ]

            # messages = [
            #     {"role": "system", "content": "You are an AI assistant helping with legal reasoning."},
            #     {"role": "user", "content": f"Does the premise: \'{data['result']}\' support the hypothesis: \'{data['content']}\'? Answer with \'Yes\' or \'No\'."}
            # ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(device)

        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens= max_token_length,
            pad_token_id=tokenizer.eos_token_id
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        decoded_output= tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        results.append("Yes" if "Yes" in decoded_output else "No")

    mapping_label={"Y": "Yes", "N": "No"}
    true_labels = [mapping_label[item["label"]] for item in inference_data]
    # print(true_labels)
    # print(results)
    accuracy = np.mean(np.array(results) == np.array(true_labels))
    print(f"File {inference_data_path.split('/')[-1].split('_')[1]}. Correct answers: {np.sum(np.array(results) == np.array(true_labels))}/{len(true_labels)}, Accuracy: {accuracy}")

