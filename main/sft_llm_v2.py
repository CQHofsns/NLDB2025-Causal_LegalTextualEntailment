import json
import torch
import random
import numpy as np
import pandas as pd
import datetime as dt

from pynvml import *
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import set_seed, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer, setup_chat_format
training_file_path= "../COLIEE2025statute_data-English/llms_gen_data/finetunning/sft/9_1/llama_style_promtp2_9_1_sft_training_final.csv"
validation_file_path= "../COLIEE2025statute_data-English/llms_gen_data/finetunning/sft/9_1/llama_style_prompt2_9_1_sft_validation_final.csv"
model_name= "meta-llama/Meta-Llama-3-8B-Instruct"
# template_prompt= "Does the premise: {{premise}} support the hypothesis: {{hypothesis}}? Answer with Yes or No."
template_prompt= "Given the following premise:\n{{premise}}\nQuestion: {{hypothesis}}. Yes or No?"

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

## Dataset preparation
def preprocessing_dataset(path, valid_size= 0.1):
    dataset_dict={
        "index": list(),
        "text": list(),
        "label": list()
    }

    dataset_df= pd.read_csv(filepath_or_buffer= path, index_col= False, encoding= "utf-8")

    for _, row in tqdm(dataset_df.iterrows(), desc= "Processing dataset", total= len(dataset_df)):
        # Add orignal data
        system_prompt= "You are an AI assistant helping with legal reasoning."
        dataset_dict["index"].append(row["sample_id"])
        question= template_prompt.replace("{{premise}}", row["premise(s)"].replace("\n", " ")).replace("{{hypothesis}}", row["gt_hypotheis"].replace("\n", " "))
        answer= "Yes" if row["gt_label"]== "Y" else "No"

        chat_template_prompt= ""
        if "qwen" in model_name.lower():
            chat_template_prompt= f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            chat_template_prompt+= f"<|im_start|>user\n{question}<|im_end|>\n"
            chat_template_prompt+= f"<|im_start|>assistant\n{answer}<|im_end|>"
        elif "llama" in model_name.lower():
            chat_template_prompt= f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{system_prompt}\n"
            chat_template_prompt+= f"<|start_header_id|>user<|end_header_id|>\n{question}\n"
            chat_template_prompt+= f"<|start_header_id|>assistant<|end_header_id|>\n{answer}"
        elif "gemma" in model_name.lower():
            chat_template_prompt= f"<start_of_turn>system\n{system_prompt}<end_of_turn>\n"
            chat_template_prompt+= f"<start_of_turn>user\n{question}<end_of_turn>\n"
            chat_template_prompt+= f"<start_of_turn>assistant\n{answer}<end_of_turn>"

        dataset_dict["text"].append(chat_template_prompt)
        dataset_dict["label"].append(answer)

        # Add generated data
        dataset_dict["index"].append(row["sample_id"])

        gen_question= template_prompt.replace("{{premise}}", row["premise(s)"].replace("\n", " ")).replace("{{hypothesis}}", row["gen_hypothesis"].replace("\n", " "))
        gen_answer= "Yes" if row["gen_label"]== "Y" else "No"

        chat_template_prompt= ""
        if "qwen" in model_name.lower():
            chat_template_prompt= f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            chat_template_prompt+= f"<|im_start|>user\n{question}<|im_end|>\n"
            chat_template_prompt+= f"<|im_start|>assistant\n{answer}<|im_end|>"
        elif "llama" in model_name.lower():
            chat_template_prompt= f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{system_prompt}\n"
            chat_template_prompt+= f"<|start_header_id|>user<|end_header_id|>\n{question}\n"
            chat_template_prompt+= f"<|start_header_id|>assistant<|end_header_id|>\n{answer}"
        elif "gemma" in model_name.lower():
            chat_template_prompt= f"<start_of_turn>system\n{system_prompt}<end_of_turn>\n"
            chat_template_prompt+= f"<start_of_turn>user\n{question}<end_of_turn>\n"
            chat_template_prompt+= f"<start_of_turn>assistant\n{answer}<end_of_turn>"
        
        dataset_dict["text"].append(chat_template_prompt)
        dataset_dict["label"].append(gen_answer)

    dataset_df= pd.DataFrame(data= dataset_dict)

    train_df, validation_df= train_test_split(dataset_df, test_size= valid_size, random_state= 42, stratify= dataset_df["label"])

    train_df.to_csv(
        training_file_path,
        index= False,
        encoding= "utf-8"
    )

    validation_df.to_csv(
        validation_file_path,
        index= False,
        encoding= "utf-8"
    )

preprocessing_dataset(
    path= "../COLIEE2025statute_data-English/llms_gen_data/data_generation/Qwen2-72B-Instruct_training_dataset.csv",
    valid_size= 0.1
)

## Hyper-params setup:
get_current_time= dt.datetime.now().strftime("%d%m_%H%M")
params_dict={
    "tokenizer_name": model_name,
    "model_name": model_name,
    "use_percentile_length": True,
    "learning_rate": 2e-4,
    "batch_size": 1,
    "epochs": 15,
    "weight_decay": 0.1,
    "num_save": 3,
    "grad_accum": 32,
    "use_lora": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.3,
    "lora_target": ["q_proj", "v_proj"],
    "lora_bias": "none",
    "data_path": f"./train_out/{get_current_time}_Llama_8B_SFT"
}

os.makedirs(params_dict["data_path"], exist_ok= True)

dataset= load_dataset("csv", data_files= {
    "train": training_file_path,
    "validation": validation_file_path
})
print(f"Dataset info:\n{dataset}")

tokenizer= AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path= model_name,
    cache_dir= "../.cache",
)

if "llama" in model_name.lower():
    tokenizer.pad_token = tokenizer.eos_token

# Quantization
q_config= BitsAndBytesConfig(
    load_in_8bit= True
)

print_gpu_ultilization()
model= AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path= model_name,
    cache_dir= "../.cache",
    quantization_config= q_config,
)
print_gpu_ultilization()

if params_dict["use_lora"]:
    print("Using LoRA")
    lora_config= LoraConfig(
        r= params_dict["lora_r"],
        lora_alpha= params_dict["lora_alpha"],
        target_modules= params_dict["lora_target"],
        lora_dropout= params_dict["lora_dropout"],
        bias= params_dict["lora_bias"],
        task_type="CAUSAL_LM"
    )

    model= get_peft_model(model, lora_config)
    model.print_trainable_parameters()

if params_dict["use_percentile_length"]:
    tokenized_inputs = dataset.map(
        lambda x: tokenizer(
            text= f"{x['text']}",
            max_length= 8192,
            truncation=True, 
            padding= False
        ), 
        batched=False, 
        remove_columns=["text", "label"]
    )
    input_lenghts = [len(x) for x in tokenized_inputs["train"]["input_ids"]]
    print(len(input_lenghts))
    input_lenghts= input_lenghts+ [len(x) for x in tokenized_inputs["validation"]["input_ids"]]
    print(len(input_lenghts))
    # take 85 percentile of max length for better utilization
    max_source_length = int(np.percentile(input_lenghts, 100))
    print(f"Using percentile length, max source length: {max_source_length}")
else:
    max_source_length= 2048
    print(f"Using tokenizer max length {max_source_length}")

# Tokenize dataset
## Hàm tokenize input và label
def preprocess_function(examples, max_source_length= max_source_length):
    model_inputs= tokenizer(
        examples["text"], 
        max_length= max_source_length, 
        truncation= True, 
        padding= "max_length"
    )

    return model_inputs

print_gpu_ultilization()
tokenized_dataset= dataset.map(
    function= preprocess_function,
    batched= True,
    remove_columns= ["index", "text", "label"],
    num_proc= 24
)


## Lưu hyperparameter
params_dict["max_source_length"]= max_source_length
params_dict["template_prompt"]= template_prompt
with open(f"{params_dict['data_path']}/hyperparameters.json", "w+", encoding= "utf-8") as hyper_file:
    json.dump(params_dict, hyper_file)

sft_config= SFTConfig(
    output_dir= f"{params_dict['data_path']}/results",
    eval_strategy= "epoch",
    save_strategy= "epoch",
    logging_strategy= "epoch",
    learning_rate= params_dict["learning_rate"],
    per_device_train_batch_size= params_dict["batch_size"],
    per_device_eval_batch_size= params_dict["batch_size"],
    num_train_epochs= params_dict["epochs"],
    save_total_limit= params_dict["num_save"],
    load_best_model_at_end= True,
    gradient_accumulation_steps= params_dict["grad_accum"],
    metric_for_best_model= "eval_loss",
    greater_is_better= False,
    lr_scheduler_type= "linear",
    warmup_ratio= 0.1,
    fp16= True
)

sft_trainer= SFTTrainer(
    model= model,
    args= sft_config,
    train_dataset= dataset["train"],
    eval_dataset= dataset["validation"],
    processing_class= tokenizer,
)

print_gpu_ultilization()
sft_trainer.train()

sft_trainer.model.save_pretrained(f"{params_dict['data_path']}/save_model")