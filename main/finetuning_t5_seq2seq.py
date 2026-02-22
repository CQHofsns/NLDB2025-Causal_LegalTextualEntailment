import json
import torch
import random
import numpy as np
import pandas as pd
import datetime as dt

from pynvml import *
from tqdm import tqdm
from evaluate import load
accuracy_metric= load("accuracy")

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from peft import LoraConfig, TaskType, get_peft_model
from transformers import set_seed, AutoTokenizer, AutoModelForSeq2SeqLM, Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq

gen_model= "One-Original_Two-Augment"
choose_template= 3
split= 0.2
if choose_template== 1:
    template_prompt= "Does the premise: \'{{premise}}\' support the hypothesis: \'{{hypothesis}}\'? Answer with \'Yes\' or \'No\'."
elif choose_template== 2:
    template_prompt= "{{premise}}\nQuestion: {{hypothesis}}? Answer with Yes or No."
elif choose_template== 3:
    template_prompt= "{{premise}}\nQuestion: {{hypothesis}} True or False?"

if split== 0.1:
    training_file_path= f"../COLIEE2025statute_data-English/llms_gen_data/finetunning/seq2seq/9_1/{gen_model}_promtp{choose_template}_9_1_T5Seq2Seq_training_final.csv"
    validation_file_path= f"../COLIEE2025statute_data-English/llms_gen_data/finetunning/seq2seq/9_1/{gen_model}_prompt{choose_template}_9_1_T5Seq2Seq_validation_final.csv"
elif split== 0.2:
    training_file_path= f"../COLIEE2025statute_data-English/llms_gen_data/finetunning/seq2seq/8_2/{gen_model}_promtp{choose_template}_8_2_T5Seq2Seq_training_final.csv"
    validation_file_path= f"../COLIEE2025statute_data-English/llms_gen_data/finetunning/seq2seq/8_2/{gen_model}_prompt{choose_template}_8_2_T5Seq2Seq_validation_final.csv"

tokenizer_model_name= "google/flan-t5-xxl"
model_name= "philschmid/flan-t5-xxl-sharded-fp16"

def set_seed_value(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic= True
    torch.backends.cudnn.benchmark= False
    set_seed(value)

set_seed_value(value= 42)

def print_gpu_ultilization():
    nvmlInit()
    handle= nvmlDeviceGetHandleByIndex(0)
    info= nvmlDeviceGetMemoryInfo(handle= handle)
    print(f"--> GPU memeory occupied: {info.used//1024**2} MB\n")

# def preprocessing_dataset(path, valid_size= 0.1):
#     dataset_dict={
#         "index": list(),
#         "query": list(),
#         "label": list()
#     }

#     # ## From provided article
#     # article_df= pd.read_csv(
#     #     filepath_or_buffer= "../COLIEE2025statute_data-English/llms_gen_data/data_generation/Qwen2-72B-Instruct_training_dataset_article.csv",
#     #     encoding= "utf-8",
#     #     index_col= False
#     # )

#     # for _, row in tqdm(article_df.iterrows(), desc= "Processing dataset", total= len(article_df)):
#     #     # Add orignal data
#     #     dataset_dict["index"].append(row["sample_id"])
#     #     dataset_dict["query"].append(
#     #         template_prompt.replace(
#     #             "{{premise}}", row["premise(s)"].replace("\n", " ")
#     #         ).replace("{{hypothesis}}", row["gen_hypothesis"].replace("\n", " "))
#     #     )
#     #     dataset_dict["label"].append(row["gen_label"])

#     ## From original dataset
#     dataset_df= pd.read_csv(filepath_or_buffer= path, index_col= False, encoding= "utf-8")

#     for _, row in tqdm(dataset_df.iterrows(), desc= "Processing dataset", total= len(dataset_df)):
#         # Add orignal data
#         dataset_dict["index"].append(row["sample_id"])
#         dataset_dict["query"].append(
#             template_prompt.replace(
#                 "{{premise}}", row["premise(s)"].replace("\n", " ")
#             ).replace("{{hypothesis}}", row["gt_hypotheis"].replace("\n", " "))
#         )
#         dataset_dict["label"].append(row["gt_label"])

#         # Add counterexample data
#         dataset_dict["index"].append(row["sample_id"])
#         dataset_dict["query"].append(
#             template_prompt.replace(
#                 "{{premise}}", row["premise(s)"].replace("\n", " ")
#             ).replace("{{hypothesis}}", row["gen_hypothesis"].replace("\n", " "))
#         )
#         dataset_dict["label"].append(row["gen_label"])

#     dataset_df= pd.DataFrame(data= dataset_dict)

#     dataset_df= dataset_df.drop_duplicates()

#     train_df, validation_df= train_test_split(dataset_df, test_size= valid_size, random_state= 42, stratify= dataset_df["label"])

#     train_df.to_csv(
#         training_file_path,
#         index= False,
#         encoding= "utf-8"
#     )

#     validation_df.to_csv(
#         validation_file_path,
#         index= False,
#         encoding= "utf-8"
#     )

# preprocessing_dataset(
#     path= "../COLIEE2025statute_data-English/llms_gen_data/data_generation/Qwen2-72B-Instruct_training_dataset.csv",
#     valid_size= split
# )

def preprocessing_dataset_v2(path, valid_size= 0.1):
    original_dataset_dict={
        "index": list(),
        "query": list(),
        "label": list()  
    }

    augmented_dataset_dict={
        "index": list(),
        "query": list(),
        "label": list()
    }

    # Read data from generated files
    dataset_df= pd.read_csv(filepath_or_buffer= path, index_col= False, encoding= "utf-8")

    # Processing original dataset
    for _, row in tqdm(dataset_df.iterrows(), desc= "Processing dataset", total= len(dataset_df)):
        # Add orignal data
        original_dataset_dict["index"].append(row["sample_id"])
        original_dataset_dict["query"].append(
            template_prompt.replace(
                "{{premise}}", row["premise(s)"].replace("\n", " ")
            ).replace("{{hypothesis}}", row["gt_hypotheis"].replace("\n", " "))
        )
        original_dataset_dict["label"].append(row["gt_label"])

    original_dataset_df= pd.DataFrame(data= original_dataset_dict)
    original_dataset_df= original_dataset_df.drop_duplicates()

    # Processing augmented dataset
    for _, row in tqdm(dataset_df.iterrows(), desc= "Processing dataset", total= len(dataset_df)):
        # Add counterexample data
        augmented_dataset_dict["index"].append(row["sample_id"])
        augmented_dataset_dict["query"].append(
            template_prompt.replace(
                "{{premise}}", row["premise(s)"].replace("\n", " ")
            ).replace("{{hypothesis}}", row["gen_hypothesis"].replace("\n", " "))
        )
        augmented_dataset_dict["label"].append(row["gen_label"])

    augmented_dataset_df= pd.DataFrame(data= augmented_dataset_dict)
    augmented_dataset_df= augmented_dataset_df.drop_duplicates()
    augmented_dataset_df, _= train_test_split(augmented_dataset_df, test_size= 0.5, random_state= 42, stratify= augmented_dataset_dict["label"]) # 1:1 Case
    #augmented_dataset_df, _= train_test_split(augmented_dataset_df, test_size= 0.75, random_state= 42, stratify= augmented_dataset_dict["label"]) # 1:0.5 Case

    print(f"Original dataset size/Augmented dataset size: {len(original_dataset_df)}/{len(augmented_dataset_df)}")

    all_dataset_df= pd.concat([original_dataset_df, augmented_dataset_df], axis= 0)

    train_df, validation_df= train_test_split(original_dataset_df, test_size= valid_size, random_state= 42, stratify= original_dataset_df["label"])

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

# preprocessing_dataset_v2(
#     path= "../COLIEE2025statute_data-English/llms_gen_data/data_generation/Qwen2-72B-Instruct_training_dataset.csv",
#     valid_size= split
# )
# exit()

## Hyper-params setup:
get_current_time= dt.datetime.now().strftime("%d%m_%H%M")
params_dict={
    "tokenizer_name": "google/flan-t5-xxl",
    "model_name": "philschmid/flan-t5-xxl-sharded-fp16",
    "use_percentile_length": False,
    "learning_rate": 3e-05,
    "batch_size": 2,
    "epochs": 15,
    "weight_decay": 0.1,
    "num_save": 3,
    "grad_accum": 16,
    "use_lora": True,
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.3,
    "lora_target": ["q", "v", "k"],
    "lora_bias": "none",
    "data_path": f"./train_out/{get_current_time}_T5-Seq2Seq",
    "dataset_split": split
}

os.makedirs(params_dict["data_path"], exist_ok= True)

dataset= load_dataset("csv", data_files= {
    "train": training_file_path,
    "validation": validation_file_path
})
print(f"Dataset info:\n{dataset}")
tokenizer= AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path= tokenizer_model_name,
    cache_dir= "../.cache"
)
print_gpu_ultilization()
# special_tokens= ["_true", "_false"]
# tokenizer.add_tokens(special_tokens)


### Phương pháp cũ
# The maximum total input sequence length after tokenization.
# Sequences longer than this will be truncated, sequences shorter will be padded.
if params_dict["use_percentile_length"]:
    tokenized_inputs = dataset.map(
        lambda x: tokenizer(
            text= f"{x['query']}",
            max_length= tokenizer.model_max_length,
            truncation=True, 
            padding= False
        ), 
        batched=False, 
        remove_columns=["query", "label"]
    )
    input_lenghts = [len(x) for x in tokenized_inputs["train"]["input_ids"]]
    input_lenghts= input_lenghts+ [len(x) for x in tokenized_inputs["validation"]["input_ids"]]
    # take 85 percentile of max length for better utilization
    max_source_length = int(np.percentile(input_lenghts, 95))
    print(f"Using percentile length, max source length: {max_source_length}")
else:
    max_source_length= tokenizer.model_max_length
    print(f"Using tokenizer max length {max_source_length}")

## Lưu hyperparameter
params_dict["max_source_length"]= max_source_length
params_dict["template_prompt"]= template_prompt
with open(f"{params_dict['data_path']}/hyperparameters.json", "w+", encoding= "utf-8") as hyper_file:
    json.dump(params_dict, hyper_file)

## Hàm tokenize input và label
def preprocess_function(examples, max_source_length= max_source_length):
    model_inputs= tokenizer(examples["query"], max_length= max_source_length, truncation= True, padding= "max_length")
    targets= ["Yes" if label== "Y" else "No" for label in examples["label"]]
    labels= tokenizer(targets, max_length= 5, truncation= True, padding= "max_length")

    # Replace padding tokens in labels with -100 (ignored in loss calculation)
    labels["input_ids"]= [
        [(l if l!= tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
    ]
    model_inputs["labels"]= labels["input_ids"]

    return model_inputs

tokenized_dataset= dataset.map(
    function= preprocess_function,
    batched= True,
    remove_columns= ["index", "query", "label"]
)


model= AutoModelForSeq2SeqLM.from_pretrained(
    pretrained_model_name_or_path= "philschmid/flan-t5-xxl-sharded-fp16",
    cache_dir= "../.cache",
    num_labels= 2,
    torch_dtype=torch.float16,
    device_map= "auto"
).to("cuda")
print_gpu_ultilization()

# model.resize_token_embeddings(len(tokenizer))

if params_dict["use_lora"]:
    print("Using LoRA")
    lora_config= LoraConfig(
        r= params_dict["lora_r"],
        lora_alpha= params_dict["lora_alpha"],
        target_modules= params_dict["lora_target"],
        lora_dropout= params_dict["lora_dropout"],
        bias= params_dict["lora_bias"],
        task_type= TaskType.SEQ_2_SEQ_LM
    )

    model= get_peft_model(model= model, peft_config= lora_config)
    model.print_trainable_parameters()

data_collator= DataCollatorForSeq2Seq(
    tokenizer= tokenizer,
    model= model,
    pad_to_multiple_of= 8
)

training_args= Seq2SeqTrainingArguments(
    output_dir= f"{params_dict['data_path']}/results",
    eval_strategy= "epoch",
    save_strategy= "epoch",
    logging_strategy= "epoch",
    learning_rate= params_dict["learning_rate"],
    per_device_train_batch_size= params_dict["batch_size"],
    per_device_eval_batch_size= params_dict["batch_size"],
    num_train_epochs= params_dict["epochs"],
    weight_decay= params_dict["weight_decay"],
    logging_dir= f"{params_dict['data_path']}/log",
    save_total_limit= params_dict["num_save"],
    load_best_model_at_end= True,
    predict_with_generate= True,
    gradient_accumulation_steps= params_dict["grad_accum"],
    metric_for_best_model= "eval_loss",
    greater_is_better= False,
    warmup_steps= 500
)

trainer= Seq2SeqTrainer(
    model= model,
    args= training_args,
    train_dataset= tokenized_dataset["train"],
    eval_dataset= tokenized_dataset["validation"],
    data_collator= data_collator,
    processing_class= tokenizer,
    # compute_metrics= evaluate_accuracy
)
print_gpu_ultilization()
trainer.train()

trainer.model.save_pretrained(f"{params_dict['data_path']}/saved_model")