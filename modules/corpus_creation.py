import glob
import json
import pandas as pd

from tqdm import tqdm
from llm_model import Qwen_Model
from xml_handler import load_samples

# File to log failed extractions
failure_log_file = "failed_extractions.txt"

# Ensure the log file is empty or created
open(failure_log_file, 'w').close()


#model_name= "meta-llama/Llama-3.3-70B-Instruct"
#quantization= "8-bit"

model_name= "Qwen/Qwen2.5-14B-Instruct"
quantization= "full"


qwen_model= Qwen_Model(model_name= model_name, quantization= quantization, cache_dir= "../.cache")
#qwen_model= Qwen_Model(model_name= "Qwen/Qwen2.5-32B-Instruct", quantization= "full", cache_dir= "../.cache")
all_file_path= glob.glob(pathname= "../old_dataset/train/*.xml")
#all_file_path= ["../old_dataset/train/riteval_H19_en.xml"]

for xml_file in all_file_path:
    statue_law_corpus= {
        "article_id": [],
        "instance_id": [],
        "law_content": [],
        "reference_article_id": [],
        "statement": [],
        "entailment_boolean": []
    }
    file_name= xml_file.split("/")[-1].replace(".xml", "")
    print(f"Procesing {xml_file}")
    instance_content= load_samples(filexml= xml_file)
    for instance in tqdm(instance_content):
        max_retries = 5
        attempt = 0
        success = False
        
        while attempt < max_retries:
            try:
                raw_article_extraction= qwen_model.law_structure_extraction(input_law= instance["result"]).replace("\n", "\\n")
                article_extraction= json.loads(raw_article_extraction)
                for i in range(len(article_extraction["article_id"])):
                    statue_law_corpus["instance_id"].append(instance["index"])
                    statue_law_corpus["article_id"].append(article_extraction["article_id"][i])
                    statue_law_corpus["law_content"].append(article_extraction["content"][i])
                    statue_law_corpus["reference_article_id"].append(article_extraction["reference_article"][i])
                    statue_law_corpus["statement"].append(instance["content"].replace("\n", " ").replace("\r", " "))
                    statue_law_corpus["entailment_boolean"].append(instance["label"])

                success= True
                break
            except Exception as e:
                attempt += 1
                print(f"Attempt {attempt} failed for instance {instance['index']} with error {e}. Retrying...")

        # Log failure after max retries
        if not success:
            print(raw_article_extraction)
            with open(failure_log_file, 'a') as log_file:
                log_file.write(f"Failed to extract at instance index: {instance['index']}\n")
            print(f"Logged failure for instance {instance['index']} after {max_retries} attempts.")

    statue_law_corpus_df= pd.DataFrame(data= statue_law_corpus)
    statue_law_corpus_df.to_csv(
        path_or_buf= f"../statue_law_corpus/statue_law_corpus_{file_name}_{model_name.replace('/', '_')}_{quantization}_statue_law_corpus.csv",
        index= False,
        encoding= "utf-8"
    )
