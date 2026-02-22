import ast
import pandas as pd

from tqdm import tqdm
from llm_model import Qwen_Model

csv_path= "../COLIEE2025statute_data-English/article_data"
file_name= "all_article_part"

print("Loading model..")
qwen_model= Qwen_Model(
    model_name= "Qwen/Qwen2-72B-Instruct", 
    quantization= "4-bit", 
    cache_dir= "../.cache", 
    temperature= 0.5, 
    max_tokens= 1024
)

print("Loading raw dataset...")
data_1= pd.read_csv(
    filepath_or_buffer= f"{csv_path}/{file_name}1_ref.csv",
    index_col= False,
    encoding= "utf-8"
)

data_2= pd.read_csv(
    filepath_or_buffer= f"{csv_path}/{file_name}2_ref.csv",
    index_col= False,
    encoding= "utf-8"
)

data_3= pd.read_csv(
    filepath_or_buffer= f"{csv_path}/{file_name}3_ref.csv",
    index_col= False,
    encoding= "utf-8"
)

all_data_list= [data_1, data_2, data_3]

all_data= pd.concat(objs= all_data_list, axis=0)
ids_list= all_data['article_id'].to_list()

print("Processing...")
ref_data= list()
for _, row in tqdm(all_data.iterrows(), total= len(all_data)):
    support_ids= ast.literal_eval(row["mentioned_article"])
    # print(support_ids)
    # print(type(support_ids))
    if "None" in support_ids:
        ref_data.append("None")
        continue
    else:
        original_law_article= f"{row['article_id']}\n{row['content']}"
        support_context= ""
        for support_article in support_ids:
            id= support_article.replace("Article ","").strip()
            if id in ids_list:
                content= all_data[all_data['article_id']== id]['content'].values[0]
                # print(id)
                # print(content)
                support_context+= f"{support_article}\n{content}\n"
            
        text_input={
            "original": original_law_article,
            "support": support_article
        }
        qwen_answer= qwen_model.reference_extraction(text= text_input, task= "reference")

        ref_data.append(qwen_answer)

all_data["reference_context"]= ref_data

print("Save the dataset")
all_data.to_csv(
    path_or_buf= f"{csv_path}/{file_name}_final.csv",
    index= False,
    encoding= "utf-8"
)