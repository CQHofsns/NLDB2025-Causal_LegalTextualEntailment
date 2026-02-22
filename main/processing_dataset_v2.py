import pandas as pd


from tqdm import tqdm
from sklearn.model_selection import train_test_split

gen_model= "Original_HalfAugment"
choose_template= 1
split= 0.1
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
    #augmented_dataset_df, _= train_test_split(augmented_dataset_df, test_size= 0.5, random_state= 42, stratify= augmented_dataset_dict["label"]) # 1:1 Case
    augmented_dataset_df, _= train_test_split(augmented_dataset_df, test_size= 0.75, random_state= 42, stratify= augmented_dataset_dict["label"]) # 1:0.5 Case

    all_dataset_df= pd.concat([original_dataset_df, augmented_dataset_df], axis= 0)

    train_df, validation_df= train_test_split(all_dataset_df, test_size= valid_size, random_state= 42, stratify= dataset_df["label"])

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

preprocessing_dataset_v2(
    path= "../COLIEE2025statute_data-English/llms_gen_data/data_generation/Qwen2-72B-Instruct_training_dataset.csv",
    valid_size= split
)