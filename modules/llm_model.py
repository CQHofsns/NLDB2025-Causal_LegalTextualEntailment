import os
import glob
import time
import json
import torch
import argparse
import xml_handler
import pandas as pd
import regex as re
import datetime as dt

from tqdm import tqdm
#from bm25_legal_bert_retriever import few_shot_initialize, few_shot_generator
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, BitsAndBytesConfig

### BERT model master class:
class BERT_model:
    def __init__(self, model_name, device, cache_dir= "../.cache"):
        self.device= device
        
        self.tokenizer= AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path= model_name, 
            cache_dir= cache_dir
        )

        self.bert_model= AutoModel.from_pretrained(
            pretrained_model_name_or_path= model_name, 
            cache_dir= cache_dir
        )

        self.bert_model.to(self.device)

    def _get_single_embedding(self, sentence, strategy= "pooler"):
        """
        last is for token-level tasks, such as token classification (e.g., Named Entity Recognition) or sequence tagging.
        pooler is for sequence-level tasks, such as text classification or sentiment analysis.
        """
        tokenized_input= self.tokenizer(text= sentence, return_tensors= "pt", padding= True, truncation= True, max_length= 512).to(self.device)
        with torch.no_grad():
            model_outputs= self.bert_model(**tokenized_input)
            if strategy== "last":
                return model_outputs.last_hidden_states
            elif strategy== "pooler":
                return model_outputs.pooler_output
            
    def get_corpus_embedding(self, corpus_list, batch_size= 16, strategy= "pooler"):
        """
        last is for token-level tasks, such as token classification (e.g., Named Entity Recognition) or sequence tagging.
        pooler is for sequence-level tasks, such as text classification or sentiment analysis.
        """
        corpus_embedding= list()
        for i in range(0, len(corpus_list), batch_size):
            batch_corpus= corpus_list[i:i+batch_size]
            tokenized_input= self.tokenizer(batch_corpus, return_tensors= "pt", padding= True, truncation= True, max_length= 1024).to(self.device)
            with torch.no_grad():
                model_outputs= self.bert_model(**tokenized_input)
                if strategy== "last":
                    return model_outputs.last_hidden_states
                elif strategy== "pooler":
                    return model_outputs.pooler_output
        
        return torch.cat(corpus_embedding, dim= 0)
    
    def retriever_from_corpus(self, query, corpus_embedding, top_n= 3):
        query_embedding= self._get_single_embedding(sentence= query, strategy= "last")
        similarity_score= torch.nn.functional.cosine_similarity(query_embedding, corpus_embedding)

        return torch.topk(similarity_score, top_n).indices.tolist()
    
    def compare_similarity_two_text(self, text1, text2):
        text1_embedding= self._get_single_embedding(sentence= text1, strategy= "pooler")
        text2_embedding= self._get_single_embedding(sentence= text2, strategy= "pooler")

        score= torch.nn.functional.cosine_similarity(x1= text1_embedding, x2= text2_embedding).cpu()
        return score.item()

### Qwern Model master class:
class Qwen_Model:
    def __init__(self, model_name, quantization, cache_dir, temperature, max_tokens):
        os.makedirs(name= cache_dir, exist_ok= True)
        self.temperature= temperature

        print(f"Load model {model_name}")
        if quantization== "8-bit":
            quantization_config= BitsAndBytesConfig(load_in_8bit= True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config= quantization_config,
                torch_dtype="auto",
                cache_dir= cache_dir
            )
            self.max_new_tokens= max_tokens
        elif quantization== "4-bit":
            quantization_config= BitsAndBytesConfig(load_in_4bit= True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config= quantization_config,
                torch_dtype="auto",
                cache_dir= cache_dir
            )
            self.max_new_tokens= max_tokens
        elif quantization== "full":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype="auto",
                cache_dir= cache_dir
            )

            self.max_new_tokens= max_tokens #Default

            self.model.to("cuda")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir= cache_dir)
    
    def _generate_with_prompt(self, user_content, system_prompt):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens= self.max_new_tokens,
            temperature= self.temperature
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    def law_structure_extraction(self, input_law):
        system_prompt= """
You are a legal expert and NLP assistant. Your task is to read the following paragraph of statue law article and extract these entities and answer in **python dictionary**:
1. **article_id**: Is the article number at the begining of each law article
2. **content**: The law article's content

## Instruction:
1. Answer only the predefined format in the **Output format**.
2. Do not explain or say anything, please strictly follow Instruction number 1.
3. In the **content**, remove all line breaks, tabs, or returns. Do **not** leave raw line breaks or tabs in the string.

## Output format:
{"article_id": <Article XXX> (data type: list), "content": <content> (data type: list), "reference_article": <refering article list> (data type: list)}

## Example:
Input Text:
Article 398-2
(1) Mortgages may be created, by an establishing act, in order to secure unspecified claims of a certain scope, up to the limit of a maximum amount.
(2) The scope of the unspecified claims to be secured by the mortgage under the provisions of the preceding paragraph (hereinafter referred to as &quot;revolving mortgage&quot;) must be prescribed by limiting the scope to claims arising from specific contracts with the obligor for continuous transactions or other claims arising from certain kinds of transactions with the obligor.
(3) Claims that arise continuously with the obligor pursuant to a specific cause, claims under negotiable instruments or checks, or electronically recorded monetary claims (meaning electronically recorded monetary claims prescribed in Article 2, paragraph (1) of the Electronically Recorded Monetary Claims Act (Act No. 102 of 2007); the same applies in paragraph (2) of the following Article) may be treated as claims that are to be secured by a revolving mortgage, notwithstanding the provisions of the preceding paragraph.

Answer: {"article_id": ["Article 398-2"], "content": ["(1) Mortgages may be created, by an establishing act, in order to secure unspecified claims of a certain scope, up to the limit of a maximum amount.(2) The scope of the unspecified claims to be secured by the mortgage under the provisions of the preceding paragraph (hereinafter referred to as &quot;revolving mortgage&quot;) must be prescribed by limiting the scope to claims arising from specific contracts with the obligor for continuous transactions or other claims arising from certain kinds of transactions with the obligor.(3) Claims that arise continuously with the obligor pursuant to a specific cause, claims under negotiable instruments or checks, or electronically recorded monetary claims (meaning electronically recorded monetary claims prescribed in Article 2, paragraph (1) of the Electronically Recorded Monetary Claims Act (Act No. 102 of 2007); the same applies in paragraph (2) of the following Article) may be treated as claims that are to be secured by a revolving mortgage, notwithstanding the provisions of the preceding paragraph."],"reference_article": [["Article 2, paragraph (1)", "Article 2, paragraph (2)"]]}

----
Input Text:
Article 9
A juridical act performed by an adult ward is voidable;provided, however, that this does not apply to the purchase of daily necessities or to any other act involved in day-to-day life.
Article 120
(1) An act that is voidable on the grounds of the qualified legal capacity to act of the person who did the act may be rescinded only by the person with qualified legal capacity (in the case of an act performed by the person as a legal representative of another person with limited capacity, including that other person with limited capacity), or an agent or successor thereof, or a person who has the authority to give consent thereto.
(2) An act that is voidable on the grounds of a mistake, fraud or duress may be rescinded only by the person who made the defective manifestation of intention, or an agent or successor thereof.

Answer: {"article_id": ["Article 9", "Article 120"], "content": ["A juridical act performed by an adult ward is voidable;provided, however, that this does not apply to the purchase of daily necessities or to any other act involved in day-to-day life.", "(1) An act that is voidable on the grounds of the qualified legal capacity to act of the person who did the act may be rescinded only by the person with qualified legal capacity (in the case of an act performed by the person as a legal representative of another person with limited capacity, including that other person with limited capacity), or an agent or successor thereof, or a person who has the authority to give consent thereto.(2) An act that is voidable on the grounds of a mistake, fraud or duress may be rescinded only by the person who made the defective manifestation of intention, or an agent or successor thereof."],"reference_article": ["None", "None"]}

----
Input Text:
Article 152
(1) If a right is acknowledged, a new period of prescription commences to run at the time of the acknowledgment.
(2) With respect to the disposition of the right of the other party, an acknowledgment referred to in the preceding paragraph does not require unlimited capacity to act or authority.
Article 153
(1) The postponement of the expiry of prescription period or the renewal of prescription period under the provisions of Article 147
or Article 148
is effective only between the parties with respect to whom grounds to postpone the expiry of prescription period or to renew prescription period have arisen and their successors.
(2) The postponement of expiry of prescription period under the provisions of Articles 149 through 151 is effective only between the parties with respect to whom grounds to postpone the expiry of prescription period have arisen and their successors.
(3) The renewal of prescription period under the provisions of the preceding Article is effective only between the parties with respect to whom grounds to renew prescription period have arisen and their successors.
Article 458
The provisions of Article 438, Article 439, paragraph (1), Article 440, and Article 441
apply mutatis mutandis to circumstances which arise with regard to the guarantor that bears the obligation jointly and severally with the principal obligor.
Article 441
Except in cases prescribed in Articles 438, Article 439, paragraph (1), and the preceding Article, any circumstances which have arisen with respect to one of the joint and several obligors is not effective in relation to other joint and several obligors;provided, however, that if the obligee and one of the other joint and several obligors manifest a different intention, their intention prevails with respect to the effect in relation to the remaining other joint and several obligees.

Answer: {"article_id": ["Article 152", "Article 153", "Article 458", "Article 441"], "content": ["(1) If a right is acknowledged, a new period of prescription commences to run at the time of the acknowledgment.(2) With respect to the disposition of the right of the other party, an acknowledgment referred to in the preceding paragraph does not require unlimited capacity to act or authority.", "(1) The postponement of the expiry of prescription period or the renewal of prescription period under the provisions of Article 147 or Article 148 is effective only between the parties with respect to whom grounds to postpone the expiry of prescription period or to renew prescription period have arisen and their successors.(2) The postponement of expiry of prescription period under the provisions of Articles 149 through 151 is effective only between the parties with respect to whom grounds to postpone the expiry of prescription period have arisen and their successors.(3) The renewal of prescription period under the provisions of the preceding Article is effective only between the parties with respect to whom grounds to renew prescription period have arisen and their successors.", "The provisions of Article 438, Article 439, paragraph (1), Article 440, and Article 441 apply mutatis mutandis to circumstances which arise with regard to the guarantor that bears the obligation jointly and severally with the principal obligor.", "Except in cases prescribed in Articles 438, Article 439, paragraph (1), and the preceding Article, any circumstances which have arisen with respect to one of the joint and several obligors is not effective in relation to other joint and several obligors;provided, however, that if the obligee and one of the other joint and several obligors manifest a different intention, their intention prevails with respect to the effect in relation to the remaining other joint and several obligees."],"reference_article": ["None", ["Article 147", "Article 148", "Article 152"], ["Article 438", "Article 439, paragraph (1)", "Article 440", "Article 441"], ["Article 438", "Article 439, paragraph (1)", "Article 440"]]}
----
"""
        user_content= f"""
Input Text:
{input_law}

Answer:
"""
        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer
    
    def causal_condition_extraction(self, target_article, support_article):
        system_prompt= """
You are a legal reasoning assistant specializing in analyzing **causal relationships** in legal texts. Your task is to extract and structure the causal relationships found in the given legal article by using both the main text (Premise) and any provided Support context.

## Input Structure:
- **Premise:** The primary legal article text.
- **Support context (Optional):** Additional legal text that provides context or further explanation related to the Premise.

## Notation:
1. **"cause_entity" (C):** The entity that initiates the effect.
2. **"effect_entity" (E):** The entity that is influenced or produced by the cause.
3. **"confounder" (X):** An external entity that affects both the cause and the effect.

## Causal Relationship Explanation:
1. **Basic Causal Relationship:** Represented as `C -> E` (C causes E).
2. **Multiple Causes for a Single Effect:** When more than one cause triggers the same effect, e.g., `C1 -> E` and `C2 -> E`.
3. **Complex Relationships with Confounders:** When a confounder is present, represent the relationship as `C -> E`, along with `X -> C` and `X -> E`.
4. **Chain Relationships:** When an effect itself becomes a cause (e.g., `C1 -> E1 -> E2`).

## Instructions:
1. Read the **Premise** (the main legal article) and the **Support context** carefully.
2. Identify all cause-effect relationships between the **entities** mentioned in the Premise. Use the Support context to clarify or expand on these relationships where necessary.
3. Break down the legal article (including its support context) into **small conditional statements** that explicitly state the causal relationships.
4. For each causal relationship identified, extract the following details:
   - **cause_entity:** The entity that triggers the effect.
   - **effect_entity:** The entity affected by the cause.
   - **causal_statement:** A concise statement that explains the causal rule derived from the article.
5. If multiple causal relationships exist, include all of them in your JSON output.
6. If no causal relationships are found, return a JSON object with an empty array.

### Example 1 (With support context):
**Premise**:
Article 489:
(1) If the obligor is liable to pay interest and expenses in addition to principal with respect to one or more obligations (if the obligor bears two or more obligations, limited to when the obligor bears these obligations requiring the same kind of payment or delivery to the same obligee), and the person that performs the obligations makes payment or delivery which is not sufficient to extinguish the obligation in its entirety must be appropriated first to expenses, and then to interest and principal, in this order.
(2) The provisions of the preceding Article apply mutatis mutandis in the case referred to in the preceding paragraph in which the person makes payment or delivery which is not sufficient to extinguish any of expenses, interest or principal in whole.

-----
Support context:
Article 488
(1) If an obligor bears to a single obligee two or more obligations which require the same kind of payment or delivery, and the payment or delivery provided in performance of the obligations is not sufficient to extinguish all of these obligations (excluding the case prescribed in paragraph (1) of the following Article), the person that makes the performance may, at the time of the payment or delivery, designate a particular obligation to which that performance should be appropriated before any others.
(2) If the person performing an obligation does not make the designation under the provisions of the preceding paragraph, the person receiving the performance may, at the time of such receipt, designate a particular obligation to which such performance should be appropriated before any others; provided, however, that this does not apply if the person performing the obligation immediately raises an objection to that appropriation.
(3) The designation of the appropriation of the performance under the preceding two paragraphs is effected through a manifestation of intention to the counterparty.
(4) Neither the person that makes the performance nor the person that accepts the performance makes designation under the provisions of paragraph (1) or paragraph (2), the performance is appropriated pursuant to the provisions of the following items:
(i) if the obligations include those which are due and those which are not yet due, the performance is appropriated to those which are due;
(ii) if all obligations are due, or none of the obligations is due, the performance is appropriated in the order of the obligations which are to result in more benefit to the obligor when performed;
(iii) if all obligations would have equal benefit to the obligor when performed, the performance is appropriated in the order of the obligations which have, or should have, the earliest due date; or
(iv) the performance of obligations which are equal in terms of the particulars set forth in the preceding two items is appropriated in proportion to the amount of each obligation.
-----

**Answer**:
{
  "causal_relationships": [
    {
      "cause_entity": "Payment or delivery insufficient to extinguish the entire obligation (covering expenses, interest, and principal)",
      "effect_entity": "Performance is appropriated first to expenses, then to interest, and finally to principal",
      "causal_statement": "If the obligor’s payment/delivery is not sufficient to fully extinguish the obligation, the allocation must follow the order: expenses, then interest, then principal."
    },
    {
      "cause_entity": "Payment or delivery insufficient to extinguish any one of expenses, interest, or principal in whole",
      "effect_entity": "The same appropriation order applies as specified in Article 489(1)",
      "causal_statement": "When payment/delivery does not completely settle any of the components, the prescribed appropriation order (expenses → interest → principal) is applied."
    },
    {
      "cause_entity": "Multiple obligations exist and the payment/delivery is insufficient to cover all",
      "effect_entity": "The person performing the performance may designate a particular obligation for appropriation",
      "causal_statement": "If an obligor owes two or more obligations to the same obligee and the performance is insufficient to extinguish all, the performer may designate which obligation should receive the payment/delivery."
    },
    {
      "cause_entity": "No designation made by the performer for the appropriation of performance",
      "effect_entity": "The person receiving the performance may designate the obligation for appropriation, unless the performer objects",
      "causal_statement": "If the performer does not designate an obligation, then the recipient can designate one, provided the performer does not immediately object."
    },
    {
      "cause_entity": "Neither party makes a designation regarding appropriation",
      "effect_entity": "Performance is appropriated by default according to a set priority (due obligations first, then based on benefit, due date, or proportional amount)",
      "causal_statement": "In the absence of any designation by either party, the performance is allocated following the default rules: prioritizing due obligations; if all or none are due, then based on which yields more benefit, the earliest due date, or proportionally by amount."
    },
    {
      "cause_entity": "A designation of appropriation is made by either party",
      "effect_entity": "The counterparty is informed through a manifestation of intention",
      "causal_statement": "Any designation regarding the appropriation of performance must be communicated to the counterparty via an expressed intention."
    }
  ]
}

### Example 2:
**Premise**:
Notwithstanding the provisions of the preceding two Articles, if the person that makes performance and the person that accepts performance agree on the order of appropriation of performance, the performance is appropriated according to the agreed-upon order.

**Answer**:
{
  "causal_relationships": [
    {
      "cause_entity": "Agreement between the performing and accepting parties on the order of appropriation",
      "effect_entity": "Performance is appropriated according to the agreed-upon order",
      "causal_statement": "When the person making performance and the person accepting performance agree on the order of appropriation, the performance is allocated based on that agreement, regardless of the default rules set by preceding articles."
    }
  ]
}
"""
        user_content= f"""
**Premise**:
{target_article}

{support_article}

**Answer**:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def support_summarization(self, support_context):
        print("Support summarization called")
        system_prompt= """
You are a legal summarization assistant specializing in abstractive summarization of legal texts. Your task is to read the provided legal support context—which consists of one or more legal articles—and generate a concise, coherent summary that captures the overall meaning and key points of the article in approximately 5-6 sentences.

### Instructions:
1. **Read Thoroughly:**  
   Carefully read the entire support context text.

2. **Identify Key Elements:**  
   Determine the main themes, conditions, obligations, priorities, and exceptions described in the text.

3. **Generate an Abstractive Summary:**  
   - Write a summary in your own words that clearly explains what the article is about.
   - Your summary should mention the primary purpose of the article, the key conditions or premises, the obligations or requirements imposed, the order or hierarchy in which these obligations are to be fulfilled, and any notable exceptions or clarifications.
   - Aim to synthesize the content into around 10-15 well-structured sentences.

4. **Output Format:**  
   Return your final answer as a single coherent paragraph containing 5-6 sentences. Do not include bullet points or additional commentary.

### Example (Based on a hypothetical support context):
### Example Input 1 (Single Article):
-----
Support context
Article 488
(1) If an obligor bears to a single obligee two or more obligations which require the same kind of payment or delivery, and the payment or delivery provided in performance of the obligations is not sufficient to extinguish all of these obligations (excluding the case prescribed in paragraph (1) of the following Article), the person that makes the performance may, at the time of the payment or delivery, designate a particular obligation to which that performance should be appropriated before any others.
(2) If the person performing an obligation does not make the designation under the provisions of the preceding paragraph, the person receiving the performance may, at the time of such receipt, designate a particular obligation to which such performance should be appropriated before any others; provided, however, that this does not apply if the person performing the obligation immediately raises an objection to that appropriation.
(3) The designation of the appropriation of the performance under the preceding two paragraphs is effected through a manifestation of intention to the counterparty.
(4) Neither the person that makes the performance nor the person that accepts the performance makes designation under the provisions of paragraph (1) or paragraph (2), the performance is appropriated pursuant to the provisions of the following items:
(i) if the obligations include those which are due and those which are not yet due, the performance is appropriated to those which are due;
(ii) if all obligations are due, or none of the obligations is due, the performance is appropriated in the order of the obligations which are to result in more benefit to the obligor when performed;
(iii) if all obligations would have equal benefit to the obligor when performed, the performance is appropriated in the order of the obligations which have, or should have, the earliest due date; or
(iv) the performance of obligations which are equal in terms of the particulars set forth in the preceding two items is appropriated in proportion to the amount of each obligation.
-----

### Example Output 1 (Single Article):
Summarized Article 488
When an obligor owes multiple obligations of the same nature to a single obligee but cannot fully satisfy all of them, they have the right to designate which obligation their payment or delivery should be applied to first. If the obligor does not make such a designation, the obligee may decide how to allocate the performance, unless the obligor objects immediately. This designation is made through a clear expression of intent. If neither party specifies an appropriation, the law provides a hierarchy for allocation: first, obligations that are due take precedence over those not yet due; second, if all obligations are either due or not due, the performance is applied to the one most beneficial to the obligor; third, if benefits are equal, the earliest due obligation is prioritized; and finally, if obligations remain indistinguishable by these criteria, the payment is distributed proportionally among them.

### Example Input 2 (Multiple Articles):
-----
Support context
Article 432
If the subject matter of a claim is divisible by nature, and two or more persons hold the claim jointly and severally based on the provisions of laws and regulations or the manifestation of intention of the parties, each obligee may request the performance in whole or in part for the benefit of all obligees, and the obligor may perform for each obligee for the benefit of all obligees.
Article 433
If there is a novation or release between one of the joint and several obligees and the obligor, the other obligees may not request performance of the part concerning the benefit which should have been allocated to that one obligee if the obligee did not lose the relevant right.
Article 434
If the obligor has a claim against one of the joint and several obligees, and the obligor invokes a set-off, the set-off becomes effective against other joint and several obligees as well.
Article 435
If there is a merger between one of the joint and several obligees and the obligor, the obligor is deemed to have performed the obligation.
-----

### Example Output 2 (Multiple Articles):
Article 432: When multiple obligees hold a joint and several claim for a divisible obligation, each obligee has the right to demand full or partial performance for the benefit of all, and the obligor may perform for any obligee with the same effect.

Article 433: If one joint and several obligee's claim is extinguished due to novation or release, the remaining obligees lose the right to claim that portion of the obligation that would have been allocated to the released obligee.

Article 434: If the obligor has a claim against one of the joint and several obligees and offsets it, the set-off applies to all obligees, reducing the total obligation accordingly.

Article 435: If one of the joint and several obligees merges with the obligor, the obligation is considered fulfilled, as the roles of creditor and debtor effectively merge.
"""

        user_content= f"""
### Input:
{support_context}

### Output:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer
    
    def reasoning_extraction(self, input_law):
        system_prompt= """
You are a highly skilled legal expert specializing in statute law entailment. Your task is explain why the following **hypothesis** is entailed based on the given **premise(s)**. Provide detailed reasoning, breaking down entities, actions, and relationships clearly.

"""
        user_content= f"""
Given the following:
- **Premise(s)**:
{input_law["result"]}
---------
- **Hypothesis**:
{input_law["content"]}
---------
--> **Entailment**: {input_law["label"]}

Your reasoning:

"""
        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer
    
    def n_shot_entailment_classification(self, system_prompt, input_law):
        user_content= f"""
**Premise(s)**:
{input_law["result"]}

**Hypothesis statement**:
{input_law["content"]}

Your answer:

"""
        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def feature_extraction(self, input_law):
        system_prompt= """
You are a highly skilled legal expert. Your task is to determine whether the given **hypothesis statement** is logically entailed by the provided **premise(s)** through a detailed legal analysis. Use the following structured instructions to ensure accurate reasoning.

### Step-by-Step Instructions:
1. **Analyze the Premise(s)**:
   - Carefully read each law article in the premise(s).
   - Identify the key **entities**, **actions**, **conditions**, and **outcomes** described.
   - Determine the logical relationships between these elements and any limitations or exceptions stated.

2. **Analyze the Hypothesis Statement**:
   - Carefully read the **hypothesis statement**.
   - Identify the key **entities**, **actions**, **conditions**, and **outcomes**.
   - Determine the logical relationships between these elements as stated in the hypothesis.

3. **Step-by-Step Comparison**:
   - Identify if the information in the **hypothesis statement** is either explicitly stated, logically implied, or consistent with the **premise(s)**.
   - If the hypothesis introduces **new information** not present in the premise(s) or contradicts the premise(s), consider it as not entailed.
   - If the hypothesis is directly supported by the premise(s) or logically follows from the premise(s), consider it as entailed.

4. **Final Reasoning and Decision**:
   - Based on your analysis, determine if the **hypothesis statement** is **entailment** (Yes) or **not entailment** (No) from the **premise(s)**.
   - Assign a **confidence score** (between 0 and 1) reflecting your certainty in the conclusion.

5. **Strict Output Requirements**:
   - Provide your final response in the **Output format** without any additional text or explanation.

### Output format:
["<Binary answer: \"Yes\" or \"No\">" (data type: string), "<confidence score>" (data type: float)]
"""        
    
        user_content= f"""
**Premise(s)**:
{input_law["result"]}
**Hypothesis statement**:
{input_law["content"]}
Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def data_generation(self, input_law):
        if input_law["label"]== "Y":
            system_prompt= """
You are a legal expert tasked with generating scenarios to test the boundaries of legal entailment. Given the following premise(s) and an original hypothesis statement that is currently entailed by the premise(s), your task is to **generate a new hypothesis statement that is not entailed** by the premise(s).

### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation.
- An original **Hypothesis Statement** that **is** entailed by the **Premise(s)**.

### Task:
1. Carefully read and analyze the **premise(s)** and the original **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, the **causal relationships** described in the premise(s) and why the original **hypothesis statement** is entailed by the **premise(s)**.
2. Based on your understanding and the preceding analysis, create a **new hypothesis statement** that **clearly does not follow** logically from the premise(s).
   - Ensure the new hypothesis statement introduces elements, conditions, or conclusions that are **not explicitly or implicitly supported** by the premise(s).
   - Highlight the specific part(s) of the hypothesis that contradict or are missing in the premise(s).
3. Provide a clear explanation for why your new hypothesis statement is not entailed by the premise(s). Be explicit in identifying the gaps or contradictions between the hypothesis and the premise(s).

### Answer's Output Format:
- Return your answer **strictly** in the following Python list format without any deviation or explanation:
["<new hypothesis statement>","<explanation for why this new hypothesis statement is not entailed>"]

"""
            #print(system_prompt)
            user_content= f"""
### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation:
{input_law["result"]}

- An original **Hypothesis Statement** that **is** entailed by the **Premise(s)**.
{input_law["content"]}

Your answer:

"""
        elif input_law["label"]== "N":
            system_prompt= """
You are a legal expert tasked with generating scenarios to test the boundaries of legal entailment. Given the following premise(s) and an original hypothesis statement that is currently not entailed by the premise(s), your task is to **generate a new hypothesis statement that is entailed** by the premise(s).

### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation.
- An original **Hypothesis Statement** that **is not** entailed by the **Premise(s)**.

### Task:
1. Carefully read and analyze the **premise(s)** and the original **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, the **causal relationships** described in the premise(s) and why the original **hypothesis statement** is not entailed by the **premise(s)**.
2. Based on your understanding and the preceding analysis, create a new hypothesis statement that **clearly follows** logically from the premise(s).
   - Ensure the new hypothesis statement strictly follows the scope, conditions, and limitations set by the premise(s).
   - Avoid introducing any new elements or conditions that are not explicitly or implicitly covered by the premise(s).
3. Provide a clear explanation for why your new hypothesis statement is entailed by the premise(s). Be explicit in matching specific parts of the hypothesis to corresponding elements in the premise(s).

### Answer's Output Format:
- Return your answer **strictly** in the following Python list format without any deviation or explanation:
["<new hypothesis statement>","<explanation for why this new hypothesis statement is entailed>"]

"""
            #print(system_prompt)
            user_content= f"""
### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation:
{input_law["result"]}

- An original **Hypothesis Statement** that **is not** entailed by the **Premise(s)**:
{input_law["content"]}

Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer
   
    def data_generation_v2(self, json_law_condition):
        system_prompt= """
You are a legal reasoning assistant responsible for generating **one entailed** and **one not-entailed** example based on causal relationships extracted from a legal article.

## Instructions:
1. Use the structured JSON input provided below.
2. **For entailed examples:**  
   - Construct a single sentence that **logically follows all** the causal relationships.
   - Make sure this new sentence must follow **all** the causal condition in the JSON input.
3. **For the not-entailed example:**  
   - Modify one or more causal relationships **to contradict or alter the original logic**.  
   - Ensure that the modified example **violates** at least one causal rule.
4. Return exactly **one entailed example** and **one not-entailed example** as a JSON object.

### Example 1:
**Input**:
{
  "causal_relationships": [
    {
      "cause_entity": "Obligor having multiple obligations of the same kind",
      "effect_entity": "Insufficient payment to extinguish all obligations",
      "causal_statement": "If an obligor has multiple obligations requiring the same kind of performance, and the payment or delivery is insufficient to extinguish all of them, a designation of appropriation must be made."
    },
    {
      "cause_entity": "Obligor making a designation at the time of payment",
      "effect_entity": "Specified obligation is prioritized for appropriation",
      "causal_statement": "If the obligor designates a specific obligation at the time of payment, that obligation is appropriated before any others."
    },
    {
      "cause_entity": "Obligor not making a designation",
      "effect_entity": "Obligee may designate the obligation to be appropriated",
      "causal_statement": "If the obligor does not designate an obligation, the obligee may do so at the time of receipt."
    },
    {
      "cause_entity": "Obligee making a designation",
      "effect_entity": "Obligation is appropriated accordingly unless obligor objects immediately",
      "causal_statement": "If the obligee designates an obligation for appropriation, it is effective unless the obligor immediately raises an objection."
    },
    {
      "cause_entity": "Designation being made by either party",
      "effect_entity": "Designation is valid upon manifestation of intention",
      "causal_statement": "A designation of appropriation is effected through a manifestation of intention to the counterparty."
    },
    {
      "cause_entity": "Neither obligor nor obligee making a designation",
      "effect_entity": "Appropriation follows legal default rules",
      "causal_statement": "If neither the obligor nor the obligee makes a designation, the performance is appropriated according to legal default rules."
    },
    {
      "cause_entity": "Obligations include due and not-yet-due obligations",
      "effect_entity": "Appropriation prioritizes due obligations",
      "causal_statement": "If there are both due and not-yet-due obligations, the performance is appropriated to those which are due first."
    },
    {
      "cause_entity": "All obligations are due or none are due",
      "effect_entity": "Appropriation prioritizes obligations beneficial to the obligor",
      "causal_statement": "If all obligations are due or none are due, appropriation is made in the order that results in more benefit to the obligor."
    },
    {
      "cause_entity": "Obligations provide equal benefit to the obligor",
      "effect_entity": "Appropriation follows order of earliest due date",
      "causal_statement": "If all obligations provide equal benefit to the obligor, appropriation is made in the order of earliest due date."
    },
    {
      "cause_entity": "Obligations are equal in all previous criteria",
      "effect_entity": "Appropriation is proportional to obligation amounts",
      "causal_statement": "If obligations are equal in terms of due date and benefit to the obligor, appropriation is made in proportion to the amount of each obligation."
    }
  ]
}

**Answer**:
{
  "entailed_example": "If an obligor does not designate an obligation at the time of payment, the obligee may choose which obligation to appropriate upon receipt.",
  "not_entailed_example": "If an obligor does not designate an obligation at the time of payment, the obligee must wait for a court decision before making an appropriation."
}

### Example 2:
**Input**:
{
  "causal_relationships": [
    {
      "cause_entity": "Agreement between the performing and accepting parties on the order of appropriation",
      "effect_entity": "Performance is appropriated according to the agreed-upon order",
      "causal_statement": "If the person making the performance and the person accepting the performance agree on the order of appropriation, the performance is appropriated according to their agreement, overriding the default rules in the preceding articles."
    }
  ]
}

**Answer**:
{
  "entailed_example": "If the performing and accepting parties agree on the order of appropriation, the performance must be appropriated according to their agreement.",
  "not_entailed_example": "If the performing and accepting parties agree on the order of appropriation, the performance must still follow the default legal rules regardless of their agreement."
}
"""
            #print(system_prompt)
        user_content= f"""
**Input**:
{json_law_condition}

**Answer**:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer
    
    def data_evaluation(self, 
        original_label,
        target_label,
        agent1_hypothesis,
        agent1_explanation,
        agent2_hypothesis,
        agent2_explanation,
        agent3_hypothesis,
        agent3_explanation,
        agent4_hypothesis,
        agent4_explanation,
        agent5_hypothesis,
        agent5_explanation,
        premise,
        original_hypothesis
    ):
        import random

        agents= [
            {"name": "Agent A", "hypothesis": agent1_hypothesis, "explanation": agent1_explanation},
            {"name": "Agent B", "hypothesis": agent2_hypothesis, "explanation": agent2_explanation},
            {"name": "Agent C", "hypothesis": agent3_hypothesis, "explanation": agent3_explanation},
            {"name": "Agent D", "hypothesis": agent4_hypothesis, "explanation": agent4_explanation},
            {"name": "Agent E", "hypothesis": agent5_hypothesis, "explanation": agent5_explanation},
        ]

        random.shuffle(agents)

        #print(agents)

        system_prompt= f"""
You are a highly advanced legal reasoning AI tasked with evaluating multiple counterexample hypothesis statements generated by smaller AI agents. Your goal is to choose the most appropriate hypothesis statement based on its relationship with the given premise(s) and the original hypothesis statement's entailment status.

### Given Data:
1. **Foundation Premise(s)** containing one or more legal articles.
2. **Original Hypothesis Statement** that is labeled as **{"Yes" if original_label== "Y" else "No"}** based on the **Premise(s)**.

### Agents' data for evaluation:

"""
        for i, agent in enumerate(agents, start= 1):
            system_prompt+= f"""
#### {agent['name']}:
- **Counterexample Hypothesis Statement** (target label as **{"Yes" if target_label== "Y" else "No"}**):
{agent['hypothesis']}
- **Explanation**:
{agent['explanation']}
"""

        system_prompt+= """
### Task:
1. Carefully read and analyze the **premise(s)** and the example **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, and **causal relationships** described in the premise(s) and why the original **hypothesis statement** is either **entailed** or **not entailed** by the **premise(s)**.
2. Evaluate each counterexample hypothesis statement generated by the smaller models, considering the provided explanations and your own understanding of the premise(s).
3. Choose the best counterexample hypothesis statement that either properly **challenges** the premise(s) (for an original hypothesis statement that is **entailed**) or properly **supports** the premise(s) (for an original hypothesis statement that is **not entailed**).
4. Provide a detailed explanation for your choice, including why the chosen hypothesis statement is the most appropriate given the premise(s) and how it compares to the others.
5. In the explanation text, do not using breakline, keep the text as one paragraph.

### Strict Output Requirements:
- **Output Format (JSON)**:
{
  "chosen_agent": "<Agent A/Agent B/Agent C/Agent D/Agent E>",
  "explanation": "<Detailed reasoning for the chosen hypothesis statement, and why not choose the others>"
}
"""

        #print(system_prompt)
        user_content= f"""
### Given Data:
1. **Foundation Premise(s)**:
{premise}

2. **Original Hypothesis Statement** (labeled as **{"Yes" if original_label== "Y" else "No"}** based on the **Premise(s)**): 
{original_hypothesis}

Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def reference_extraction(self, text, task= "article"):
        if task== "article":
            system_prompt= """
You are a highly skilled legal expert. Your task is to extract all **reference articles** mentioned within the provided **law article** text. For each reference article, if additional details (such as specific paragraphs or sections) are provided, include them as part of the reference using a vertical bar (|) as a separator. If no reference articles are mentioned, return ["None"].

### Instructions:
- Read the entire text of the law article carefully.
- Identify any reference articles mentioned within the text. These may be explicitly named (e.g., "Article 415") or indicated as a range (e.g., "Article 432 through the preceding Article").
- For each identified reference article, extract it along with any specific detail if provided (for example, "Article 439 | paragraph (1)").
- Return your results as a Python list **without any additional explanation or commentary**.
- If no reference articles are mentioned, return ["None"].

### Answer's Output Format (Python list):
["<reference article 1>", "<reference article 2>", ..., "<reference article N>"]

### Example:
## Example 1 (Single article mentioned)
**Input**:
Article 412-2:
(1) If the performance of an obligation is impossible in light of the contract or other sources of claims and the common sense in the transaction, the obligee may not request the performance of the obligation.
(2) The impossibility of the performance of an obligation based on a contract as of the time of the formation of the contract does not preclude claiming compensation for loss or damage that arises from the impossibility of the obligation pursuant to the provisions of Article 415.
**Your answer**:
["Article 415"]

## Example 2 (Articles mentioned as a range):
**Input**:
Article 435-2
Except in cases prescribed in Article 432 through the preceding Article, any act of one of the joint and several obligees or any circumstances which have arisen with respect to one of the joint and several obligees do not become effective in relation to other joint and several obligees; provided, however, that if one of the other joint and several obligees and the obligor manifest a particular intention, their intention prevails with respect to the effect in relation to the remaining other joint and several obligees.
**Your answer**:
["Article 432", "Article 433", "Article 434", "Article 435"]

## Example 3 (Article with detailed mention):
**Input**:
Article 441
Except in cases prescribed in Articles 438, Article 439, paragraph (1), and the preceding Article, any circumstances which have arisen with respect to one of the joint and several obligors is not effective in relation to other joint and several obligors; provided, however, that if the obligee and one of the other joint and several obligors manifest a different intention, their intention prevails with respect to the effect in relation to the remaining other joint and several obligees.
**Your answer**:
["Article 438", "Article 439 | paragraph (1)", "Article 440"]

## Example 4 (No article mentioned):
**Input**:
Article 439
(1) If one of the joint and several obligors has a claim against the obligee and invokes a set-off, the claim is extinguished for the benefit of all joint and several obligors.
(2) Until the joint and several obligor that has the claim referred to in the preceding paragraph invokes a set-off, other joint and several obligors may refuse to perform the obligation to the obligee only to the extent of that joint and several obligor's share of the obligation.
**Your answer**:
["None"]

"""        
        
            user_content= f"""
**Input**:
{text}

**Your answer**:

"""
        elif task== "reference":
            system_prompt= f"""
You are a highly skilled legal expert. Your task is to extract the complete reference context from the provided support law article(s) that is mentioned in the original law article text. The "reference context" is defined as the full text (or the specifically referenced portion) from the support law article exactly as it appears.

### Instructions:
1. Read the entire text of the original law article carefully.
2. Identify all references to support law article(s) in the original law article (e.g., "Article 7", "Articles 438, 439, paragraph (1)", etc.).
3. For each identified reference:
   - Locate the corresponding support law article in the provided support law article(s).
   - If the original law article refers to the entire support law article, extract and return the complete text of that support law article.
   - If the original law article refers only to a specific part (e.g., a particular paragraph), extract and return only that portion from the support law article.
4. Preserve the original formatting (line breaks, punctuation, etc.) of the support law article text in your output.
5. Combine the extracted contexts from all referenced support law articles into a single string. If there are multiple, separate them by a blank line.
6. Return your result as a single string **without any additional commentary or explanation**.
7. If no reference context is found, return "None".

### Example:
## Example 1 (if mention a whole article):
**original law article**
Article 453
Even after the obligee has made a demand to the principal obligor in accordance with the provisions of the preceding Article, the obligee must first execute on the property of the principal obligor if the guarantor proves that the principal obligor has the financial resources to pay the obligation and that the execution can be easily performed.

**support law article**
Article 452
If an obligee has requested performance of an obligation from the guarantor, the guarantor may request the obligee to demand performance of the principal obligor first; provided, however, that this does not apply if the principal obligor is subject to an order commencing bankruptcy proceeding or if the principal obligor's whereabouts are unknown.

**Expected Answer**:
Article 452
If an obligee has requested performance of an obligation from the guarantor, the guarantor may request the obligee to demand performance of the principal obligor first; provided, however, that this does not apply if the principal obligor is subject to an order commencing bankruptcy proceeding or if the principal obligor's whereabouts are unknown.

## Example 2 (if there is only a part of articles mention):
**original law article**
Article 451
If an obligor is unable to provide a guarantor meeting the requirements set forth in any item of paragraph (1) of the preceding Article, the obligor may provide other security in lieu thereof.

**support law article**
Article 450
(1) If an obligor has the obligation to provide a guarantor, that guarantor must:
(i) be a person with capacity to act; and
(ii) have sufficient financial resources to pay the obligation.
(2) If the guarantor ceases to meet the requirements set forth in item (ii) of the preceding paragraph, the obligee may demand that some other person meeting the requirements set forth in any item of the same paragraph be substituted for that guarantor.
(3) The provisions of the preceding two paragraphs do not apply if the obligee has designated the guarantor.

**Expected Answer**:
Article 450
(1) If an obligor has the obligation to provide a guarantor, that guarantor must:
(i) be a person with capacity to act; and
(ii) have sufficient financial resources to pay the obligation.

## Example 3 (Mix case):
**original law article**
Article 441
Except in cases prescribed in Articles 438, Article 439, paragraph (1), and the preceding Article, any circumstances which have arisen with respect to one of the joint and several obligors is not effective in relation to other joint and several obligors; provided, however, that if the obligee and one of the other joint and several obligors manifest a different intention, their intention prevails with respect to the effect in relation to the remaining other joint and several obligees.

**support law article**
Article 438
If novation takes place between one of the joint and several obligors and the obligee, the claim is extinguished for the benefit of all joint and several obligors.

Article 439
(1) If one of the joint and several obligors has a claim against the obligee and invokes a set-off, the claim is extinguished for the benefit of all joint and several obligors.
(2) Until the joint and several obligor that has the claim referred to in the preceding paragraph invokes a set-off, other joint and several obligors may refuse to perform the obligation to the obligee only to the extent of that joint and several obligor's share of the obligation.

Article 440
(1) If one of the joint and several obligors has a claim against the obligee and invokes a set-off, the claim is extinguished for the benefit of all joint and several obligors.
(2) Until the joint and several obligor that has the claim referred to in the preceding paragraph invokes a set-off, other joint and several obligors may refuse to perform the obligation to the obligee only to the extent of that joint and several obligor's share of the obligation.

**Expected Answer**:
Article 438
If novation takes place between one of the joint and several obligors and the obligee, the claim is extinguished for the benefit of all joint and several obligors.

Article 439
(1) If one of the joint and several obligors has a claim against the obligee and invokes a set-off, the claim is extinguished for the benefit of all joint and several obligors.

Article 440
(1) If one of the joint and several obligors has a claim against the obligee and invokes a set-off, the claim is extinguished for the benefit of all joint and several obligors.
(2) Until the joint and several obligor that has the claim referred to in the preceding paragraph invokes a set-off, other joint and several obligors may refuse to perform the obligation to the obligee only to the extent of that joint and several obligor's share of the obligation.

"""
            user_content= f"""
**original law article**
{text['original']}

**support law article**
{text['support']}

Your answer:
"""
        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

#### LLaMa Model master class
class LLaMa_Model:
    def __init__(self, model_name, quantization, cache_dir, temperature, max_tokens):
        os.makedirs(name= cache_dir, exist_ok= True)
        self.model_name= model_name
        self.temperature= temperature

        print(f"Load model {model_name}")
        if quantization== "8-bit":
            quantization_config= BitsAndBytesConfig(load_in_8bit= True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config= quantization_config,
                torch_dtype=torch.bfloat16,
                cache_dir= cache_dir
            )
            self.max_new_tokens= max_tokens
        elif quantization== "4-bit":
            quantization_config= BitsAndBytesConfig(load_in_4bit= True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config= quantization_config,
                torch_dtype=torch.bfloat16,
                cache_dir= cache_dir
            )
            self.max_new_tokens= max_tokens
        elif quantization== "full":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                cache_dir= cache_dir
            )

            self.max_new_tokens= max_tokens #Default

            self.model.to("cuda")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir= cache_dir)

    def _generate_with_prompt(self, user_content, system_prompt):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        if "Meta-Llama-3-8B-Instruct" in self.model_name:
            terminators = [
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens= self.max_new_tokens,
                temperature= self.temperature,
                eos_token_id= terminators   
            )
        else:
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens= self.max_new_tokens,
                temperature= self.temperature,
            )          
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    def law_structure_extraction(self, input_law):
        system_prompt= """
You are a legal expert and NLP assistant. Your task is to read the following paragraph of statue law article and extract these entities and answer in **python dictionary**:
1. **article_id**: Is the article number at the begining of each law article
2. **content**: The law article's content
3. In the **content**, remove all line breaks, tabs, or returns. Do **not** leave raw line breaks or tabs in the string.

## Instruction:
1. Answer only the predefined format in the **Output format**.
2. Do not explain or say anything, please strictly follow Instruction number 1.
3. In the **content**, all linebreak, tab, or return must be converted into their corresponding escape sequences.

## Output format:
{"article_id": <Article XXX> (data type: list), "content": <content> (data type: list), "reference_article": <refering article list> (data type: list)}

## Example:
Input Text:
Article 398-2
(1) Mortgages may be created, by an establishing act, in order to secure unspecified claims of a certain scope, up to the limit of a maximum amount.
(2) The scope of the unspecified claims to be secured by the mortgage under the provisions of the preceding paragraph (hereinafter referred to as &quot;revolving mortgage&quot;) must be prescribed by limiting the scope to claims arising from specific contracts with the obligor for continuous transactions or other claims arising from certain kinds of transactions with the obligor.
(3) Claims that arise continuously with the obligor pursuant to a specific cause, claims under negotiable instruments or checks, or electronically recorded monetary claims (meaning electronically recorded monetary claims prescribed in Article 2, paragraph (1) of the Electronically Recorded Monetary Claims Act (Act No. 102 of 2007); the same applies in paragraph (2) of the following Article) may be treated as claims that are to be secured by a revolving mortgage, notwithstanding the provisions of the preceding paragraph.

Answer: {"article_id": ["Article 398-2"], "content": ["(1) Mortgages may be created, by an establishing act, in order to secure unspecified claims of a certain scope, up to the limit of a maximum amount.(2) The scope of the unspecified claims to be secured by the mortgage under the provisions of the preceding paragraph (hereinafter referred to as &quot;revolving mortgage&quot;) must be prescribed by limiting the scope to claims arising from specific contracts with the obligor for continuous transactions or other claims arising from certain kinds of transactions with the obligor.(3) Claims that arise continuously with the obligor pursuant to a specific cause, claims under negotiable instruments or checks, or electronically recorded monetary claims (meaning electronically recorded monetary claims prescribed in Article 2, paragraph (1) of the Electronically Recorded Monetary Claims Act (Act No. 102 of 2007); the same applies in paragraph (2) of the following Article) may be treated as claims that are to be secured by a revolving mortgage, notwithstanding the provisions of the preceding paragraph."],"reference_article": [["Article 2, paragraph (1)", "Article 2, paragraph (2)"]]}

----
Input Text:
Article 9
A juridical act performed by an adult ward is voidable;provided, however, that this does not apply to the purchase of daily necessities or to any other act involved in day-to-day life.
Article 120
(1) An act that is voidable on the grounds of the qualified legal capacity to act of the person who did the act may be rescinded only by the person with qualified legal capacity (in the case of an act performed by the person as a legal representative of another person with limited capacity, including that other person with limited capacity), or an agent or successor thereof, or a person who has the authority to give consent thereto.
(2) An act that is voidable on the grounds of a mistake, fraud or duress may be rescinded only by the person who made the defective manifestation of intention, or an agent or successor thereof.

Answer: {"article_id": ["Article 9", "Article 120"], "content": ["A juridical act performed by an adult ward is voidable;provided, however, that this does not apply to the purchase of daily necessities or to any other act involved in day-to-day life.", "(1) An act that is voidable on the grounds of the qualified legal capacity to act of the person who did the act may be rescinded only by the person with qualified legal capacity (in the case of an act performed by the person as a legal representative of another person with limited capacity, including that other person with limited capacity), or an agent or successor thereof, or a person who has the authority to give consent thereto.(2) An act that is voidable on the grounds of a mistake, fraud or duress may be rescinded only by the person who made the defective manifestation of intention, or an agent or successor thereof."],"reference_article": ["None", "None"]}

----
Input Text:
Article 152
(1) If a right is acknowledged, a new period of prescription commences to run at the time of the acknowledgment.
(2) With respect to the disposition of the right of the other party, an acknowledgment referred to in the preceding paragraph does not require unlimited capacity to act or authority.
Article 153
(1) The postponement of the expiry of prescription period or the renewal of prescription period under the provisions of Article 147
or Article 148
is effective only between the parties with respect to whom grounds to postpone the expiry of prescription period or to renew prescription period have arisen and their successors.
(2) The postponement of expiry of prescription period under the provisions of Articles 149 through 151 is effective only between the parties with respect to whom grounds to postpone the expiry of prescription period have arisen and their successors.
(3) The renewal of prescription period under the provisions of the preceding Article is effective only between the parties with respect to whom grounds to renew prescription period have arisen and their successors.
Article 458
The provisions of Article 438, Article 439, paragraph (1), Article 440, and Article 441
apply mutatis mutandis to circumstances which arise with regard to the guarantor that bears the obligation jointly and severally with the principal obligor.
Article 441
Except in cases prescribed in Articles 438, Article 439, paragraph (1), and the preceding Article, any circumstances which have arisen with respect to one of the joint and several obligors is not effective in relation to other joint and several obligors;provided, however, that if the obligee and one of the other joint and several obligors manifest a different intention, their intention prevails with respect to the effect in relation to the remaining other joint and several obligees.

Answer: {"article_id": ["Article 152", "Article 153", "Article 458", "Article 441"], "content": ["(1) If a right is acknowledged, a new period of prescription commences to run at the time of the acknowledgment.(2) With respect to the disposition of the right of the other party, an acknowledgment referred to in the preceding paragraph does not require unlimited capacity to act or authority.", "(1) The postponement of the expiry of prescription period or the renewal of prescription period under the provisions of Article 147 or Article 148 is effective only between the parties with respect to whom grounds to postpone the expiry of prescription period or to renew prescription period have arisen and their successors.(2) The postponement of expiry of prescription period under the provisions of Articles 149 through 151 is effective only between the parties with respect to whom grounds to postpone the expiry of prescription period have arisen and their successors.(3) The renewal of prescription period under the provisions of the preceding Article is effective only between the parties with respect to whom grounds to renew prescription period have arisen and their successors.", "The provisions of Article 438, Article 439, paragraph (1), Article 440, and Article 441 apply mutatis mutandis to circumstances which arise with regard to the guarantor that bears the obligation jointly and severally with the principal obligor.", "Except in cases prescribed in Articles 438, Article 439, paragraph (1), and the preceding Article, any circumstances which have arisen with respect to one of the joint and several obligors is not effective in relation to other joint and several obligors;provided, however, that if the obligee and one of the other joint and several obligors manifest a different intention, their intention prevails with respect to the effect in relation to the remaining other joint and several obligees."],"reference_article": ["None", ["Article 147", "Article 148", "Article 152"], ["Article 438", "Article 439, paragraph (1)", "Article 440", "Article 441"], ["Article 438", "Article 439, paragraph (1)", "Article 440"]]}
----
"""
        user_content= f"""
Input Text:
{input_law}

Answer:
"""
        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer
    
    def causal_entity_regnocition_few_shot(self):
        system_prompt= """
You are a legal expert and NLP assistant. Your task is to extract entities, actions, and causal relationships from the given text in JSON format. 

The JSON output should include:
1. `entities`: A list of key entities mentioned in the text.
2. `actions`: A list of key actions or events described in the text.
3. `causal_relationships`: A list of causal relationships, where each relationship contains:
   - `cause`: The cause (entity or action).
   - `effect`: The effect (entity or action).
   - `description`: A short explanation of the causal relationship.

For the given input, carefully analyze the text and output the extracted information in the specified JSON format. 

Example input:
------
(Seller's Warranty in cases of Superficies or Other Rights)Article 566 
(1)In cases where the subject matter of the sale is encumbered with for the purpose of a superficies, an emphyteusis, an easement, a right of retention or a pledge, if the buyer does not know the same and cannot achieve the purpose of the contract on account thereof, the buyer may cancel the contract. In such cases, if the contract cannot be cancelled, the buyer may only demand compensation for damages.
------

Expected JSON output:
```json
{
  "entities": [
    "subject matter of the sale",
    "superficies",
    "buyer",
    "contract",
    "damages"
  ],
  "actions": [
    "encumbered with superficies",
    "buyer does not know",
    "buyer cannot achieve purpose",
    "buyer cancels the contract",
    "buyer demands compensation"
  ],
  "causal_relationships": [
    {
      "cause": "encumbered with superficies",
      "effect": "buyer cannot achieve purpose",
      "description": "When the sale's subject matter is encumbered with superficies, the buyer cannot achieve the purpose of the contract."
    },
    {
      "cause": "buyer cannot achieve purpose",
      "effect": "buyer cancels the contract",
      "description": "If the buyer cannot achieve the purpose of the contract, they may cancel it."
    },
    {
      "cause": "contract cannot be cancelled",
      "effect": "buyer demands compensation",
      "description": "If the contract cannot be cancelled, the buyer may demand compensation for damages."
    }
  ]
}
"""
        user_content= """
Article 565
The provisions of the preceding three Articles apply mutatis mutandis if the right transferred by the seller to the buyer does not conform to the terms of the contract (including the case in which the seller fails to transfer part of a right that belongs to another person).
"""
        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def reasoning_extraction(self, input_law):
        system_prompt= """
You are a highly skilled legal expert specializing in statute law entailment. Your task is explain why the following **hypothesis** is entailed based on the given **premise(s)**. Provide detailed reasoning, breaking down entities, actions, and relationships clearly.

"""
        user_content= f"""
Given the following:
- **Premise(s)**:
{input_law["result"]}
---------
- **Hypothesis**:
{input_law["content"]}
---------
--> **Entailment**: {input_law["label"]}

Your reasoning:

"""
        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def n_shot_entailment_classification(self, system_prompt, input_law):
        user_content= f"""
**Premise(s)**:
{input_law["result"]}
**Hypothesis statement**:
{input_law["content"]}
Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def feature_extraction(self, input_law):
        system_prompt= """
You are a highly skilled legal expert. Your task is to determine whether the given **hypothesis statement** is logically entailed by the provided **premise(s)** through a detailed legal analysis. Use the following structured instructions to ensure accurate reasoning.

### Step-by-Step Instructions:
1. **Analyze the Premise(s)**:
   - Carefully read each law article in the premise(s).
   - Identify the key **entities**, **actions**, **conditions**, and **outcomes** described.
   - Determine the logical relationships between these elements and any limitations or exceptions stated.

2. **Analyze the Hypothesis Statement**:
   - Carefully read the **hypothesis statement**.
   - Identify the key **entities**, **actions**, **conditions**, and **outcomes**.
   - Determine the logical relationships between these elements as stated in the hypothesis.

3. **Step-by-Step Comparison**:
   - Identify if the information in the **hypothesis statement** is either explicitly stated, logically implied, or consistent with the **premise(s)**.
   - If the hypothesis introduces **new information** not present in the premise(s) or contradicts the premise(s), consider it as not entailed.
   - If the hypothesis is directly supported by the premise(s) or logically follows from the premise(s), consider it as entailed.

4. **Final Reasoning and Decision**:
   - Based on your analysis, determine if the **hypothesis statement** is **entailment** (Yes) or **not entailment** (No) from the **premise(s)**.
   - Assign a **confidence score** (between 0 and 1) reflecting your certainty in the conclusion.

5. **Strict Output Requirements**:
   - **Strictly adhere** to the **Output format** provided below (Python list). **Any additional text or deviation will be considered incorrect**.
   - Do **not** provide any explanations, comments, or additional information.
   - **Output format (Python list):**
     ["<Binary answer: \"Yes\" or \"No\">" (string), "<confidence score>" (float)]

### Example of Correct Output:
["Yes", 0.95]

### Example of Incorrect Output (to be avoided):
"Based on my analysis, the hypothesis statement is not entailed by the premise(s). Here is my reasoning..."

Strictly follow the correct output format.
"""
        user_content= f"""
**Premise(s)**:
{input_law["result"]}
**Hypothesis statement**:
{input_law["content"]}
Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def data_generation(self, input_law):
        if input_law["label"]== "Y":
            system_prompt= """
You are a legal expert tasked with generating scenarios to test the boundaries of legal entailment. Given the following premise(s) and an original hypothesis statement that is currently entailed by the premise(s), your task is to **generate a new hypothesis statement that is not entailed** by the premise(s).

### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation.
- An original **Hypothesis Statement** that **is** entailed by the **Premise(s)**.

### Task:
1. Carefully read and analyze the **premise(s)** and the original **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, the **causal relationships** described in the premise(s) and why the original **hypothesis statement** is entailed by the **premise(s)**.
2. Based on your understanding and the preceding analysis, create a **new hypothesis statement** that **clearly does not follow** logically from the premise(s).
   - Ensure the new hypothesis statement introduces elements, conditions, or conclusions that are **not explicitly or implicitly supported** by the premise(s).
   - Highlight the specific part(s) of the hypothesis that contradict or are missing in the premise(s).
3. Provide a clear explanation for why your new hypothesis statement is not entailed by the premise(s). Be explicit in identifying the gaps or contradictions between the hypothesis and the premise(s).

### Strict Output Requirements:
   - **Strictly adhere** to the **Answer's Output format** provided below (**JSON format**). **Any additional text or deviation will be considered incorrect**.
   - Do **not** provide any explanations, comments, or additional information.

### Answer's Output Format (JSON):
{"counterexample": "<new hypothesis statement>","explanation": "<explanation for why this new hypothesis statement is not entailed>"}

Strictly follow the correct output format.

"""
            #print(system_prompt)
            user_content= f"""
### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation:
{input_law["result"]}

- An original **Hypothesis Statement** that **is** entailed by the **Premise(s)**.
{input_law["content"]}

Your answer:

"""
        elif input_law["label"]== "N":
            system_prompt= """
You are a legal expert tasked with generating scenarios to test the boundaries of legal entailment. Given the following premise(s) and an original hypothesis statement that is currently not entailed by the premise(s), your task is to **generate a new hypothesis statement that is entailed** by the premise(s).

### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation.
- An original **Hypothesis Statement** that **is not** entailed by the **Premise(s)**.

### Task:
1. Carefully read and analyze the **premise(s)** and the original **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, the **causal relationships** described in the premise(s) and why the original **hypothesis statement** is not entailed by the **premise(s)**.
2. Based on your understanding and the preceding analysis, create a new hypothesis statement that **clearly follows** logically from the premise(s).
   - Ensure the new hypothesis statement strictly follows the scope, conditions, and limitations set by the premise(s).
   - Avoid introducing any new elements or conditions that are not explicitly or implicitly covered by the premise(s).
3. Provide a clear explanation for why your new hypothesis statement is entailed by the premise(s). Be explicit in matching specific parts of the hypothesis to corresponding elements in the premise(s).

### Strict Output Requirements:
   - **Strictly adhere** to the **Answer's Output format** provided below (**JSON format**). **Any additional text or deviation will be considered incorrect**.
   - Do **not** provide any explanations, comments, or additional information.

### Answer's Output Format (JSON):
{"counterexample": "<new hypothesis statement>","explanation": "<explanation for why this new hypothesis statement is not entailed>"}

Strictly follow the correct output format.

"""
            #print(system_prompt)
            user_content= f"""
### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation:
{input_law["result"]}

- An original **Hypothesis Statement** that **is not** entailed by the **Premise(s)**:
{input_law["content"]}

Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def data_evaluation(self, 
        original_label,
        target_label,
        agent1_hypothesis,
        agent1_explanation,
        agent2_hypothesis,
        agent2_explanation,
        agent3_hypothesis,
        agent3_explanation,
        premise,
        original_hypothesis
    ):


        system_prompt= f"""
You are a highly advanced legal reasoning AI tasked with evaluating multiple counterexample hypothesis statements generated by smaller AI agents. Your goal is to choose the most appropriate hypothesis statement based on its relationship with the given premise(s) and the original hypothesis statement's entailment status.

### Given Data:
1. **Foundation Premise(s)** containing one or more legal articles.
2. **Original Hypothesis Statement** that is labeled as **{original_label}** based on the **Premise(s)**.

### Evaluations:

#### Agent 1:
- **Counterexample Hypothesis Statement** (target label as **{target_label}**): 
{agent1_hypothesis}
- **Explanation**:
{agent1_explanation}

#### Agent 2:
- **Counterexample Hypothesis Statement** (target label as **{target_label}**): 
{agent2_hypothesis}
- **Explanation**:
{agent2_explanation}

#### Agent 3:
- **Counterexample Hypothesis Statement** (target label as **{target_label}**): 
{agent3_hypothesis}
- **Explanation**:
{agent3_explanation}

### Task:
1. Carefully read and analyze the **premise(s)** and the example **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, and **causal relationships** described in the premise(s) and why the original **hypothesis statement** is either **entailed** or **not entailed** by the **premise(s)**.
2. Evaluate each counterexample hypothesis statement generated by the smaller models, considering the provided explanations and your own understanding of the premise(s).
3. Choose the best counterexample hypothesis statement that either properly **challenges** the premise(s) (for an original hypothesis statement that is **entailed**) or properly **supports** the premise(s) (for an original hypothesis statement that is **not entailed**).
4. Provide a detailed explanation for your choice, including why the chosen hypothesis statement is the most appropriate given the premise(s) and how it compares to the others.

### Strict Output Requirements:
   - **Strictly adhere** to the **Answer's Output format** provided below (Python list). **Any additional text or deviation will be considered incorrect**.
   - Do **not** provide any explanations, comments, or additional information.
   - **Answer's Output Format (Python list):**
   ["<Chosen agent: choose between Agent 1/Agent 2/Agent 3>", "<Detailed reasoning for the chosen hypothesis statement>"]

"""

        #print(system_prompt)
        user_content= f"""
### Given Data:
1. **Foundation Premise(s)**:
{premise}

2. **Original Hypothesis Statement**: 
{original_hypothesis}

Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

#### Gemma Model master class
class Gemma_Model:
    def __init__(self, model_name, quantization, cache_dir, temperature, max_tokens):
        os.makedirs(name= cache_dir, exist_ok= True)
        self.temperature= temperature

        print(f"Load model {model_name}")
        if quantization== "8-bit":
            quantization_config= BitsAndBytesConfig(load_in_8bit= True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config= quantization_config,
                torch_dtype="auto",
                cache_dir= cache_dir
            )
            self.max_new_tokens= max_tokens
        elif quantization== "4-bit":
            quantization_config= BitsAndBytesConfig(load_in_4bit= True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config= quantization_config,
                torch_dtype="auto",
                cache_dir= cache_dir
            )
            self.max_new_tokens= max_tokens
        elif quantization== "full":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype="auto",
                cache_dir= cache_dir
            )

            self.max_new_tokens= max_tokens #Default

            self.model.to("cuda")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir= cache_dir)   

    def _generate_with_prompt(self, user_content, system_prompt):
        messages = [
            {"role": "user", "content": f"{system_prompt}\n\n{user_content}"}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer(
            text= text, 
            add_special_tokens= False, 
            return_tensors="pt"
        ).to(self.model.device)

        outputs = self.model.generate(
            **model_inputs,
            max_new_tokens= self.max_new_tokens,
            do_sample= True,
            temperature= self.temperature
        )

        decoded_output = self.tokenizer.decode(outputs[0])

        # Split the decoded output by '<start_of_turn>model' to isolate the answer
        answer_start = decoded_output.find("<start_of_turn>model")
        if answer_start != -1:
            answer = decoded_output[answer_start + len("<start_of_turn>model"):].strip()
            answer= answer.replace("<end_of_turn>", "") if "<end_of_turn>" in answer else answer
            answer= answer.replace("<eos>", "") if "<eos>" in answer else answer
            answer= answer.strip()
        else:
            answer = decoded_output.strip()

        return answer

    def feature_extraction(self, input_law):
        system_prompt= """
You are a highly skilled legal expert. Your task is to determine whether the given **hypothesis statement** is logically entailed by the provided **premise(s)** through a detailed legal analysis. Use the following structured instructions to ensure accurate reasoning.

### Step-by-Step Instructions:
1. **Analyze the Premise(s)**:
   - Carefully read each law article in the premise(s).
   - Identify the key **entities**, **actions**, **conditions**, and **outcomes** described.
   - Determine the logical relationships between these elements and any limitations or exceptions stated.

2. **Analyze the Hypothesis Statement**:
   - Carefully read the **hypothesis statement**.
   - Identify the key **entities**, **actions**, **conditions**, and **outcomes**.
   - Determine the logical relationships between these elements as stated in the hypothesis.

3. **Step-by-Step Comparison**:
   - Identify if the information in the **hypothesis statement** is either explicitly stated, logically implied, or consistent with the **premise(s)**.
   - If the hypothesis introduces **new information** not present in the premise(s) or contradicts the premise(s), consider it as not entailed.
   - If the hypothesis is directly supported by the premise(s) or logically follows from the premise(s), consider it as entailed.

4. **Final Reasoning and Decision**:
   - Based on your analysis, determine if the **hypothesis statement** is **entailment** (Yes) or **not entailment** (No) from the **premise(s)**.
   - Assign a **confidence score** (between 0 and 1) reflecting your certainty in the conclusion.

5. **Strict Output Requirements**:
   - Provide your final response in the **Output format** without any additional text or explanation.

### Output format:
["<Binary answer: \"Yes\" or \"No\">" (string), "<confidence score>" (float)]

"""        
    
        user_content= f"""
### Question:
**Premise(s)**:
{input_law["result"]}
**Hypothesis statement**:
{input_law["content"]}
Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

    def data_generation(self, input_law):
        if input_law["label"]== "Y":
            system_prompt= """
You are a legal expert tasked with generating scenarios to test the boundaries of legal entailment. Given the following premise(s) and an original hypothesis statement that is currently entailed by the premise(s), your task is to **generate a new hypothesis statement that is not entailed** by the premise(s).

### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation.
- An original **Hypothesis Statement** that **is** entailed by the **Premise(s)**.

### Task:
1. Carefully read and analyze the **premise(s)** and the original **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, the **causal relationships** described in the premise(s) and why the original **hypothesis statement** is entailed by the **premise(s)**.
2. Based on your understanding and the preceding analysis, create a **new hypothesis statement** that **clearly does not follow** logically from the premise(s).
   - Ensure the new hypothesis statement introduces elements, conditions, or conclusions that are **not explicitly or implicitly supported** by the premise(s).
   - Highlight the specific part(s) of the hypothesis that contradict or are missing in the premise(s).
3. Provide a clear explanation for why your new hypothesis statement is not entailed by the premise(s). Be explicit in identifying the gaps or contradictions between the hypothesis and the premise(s).

### Strict Output Requirements:
   - **Strictly adhere** to the **Answer's Output format** provided below (Python list). **Any additional text or deviation from this format will be considered incorrect**.
   - Do **not** provide any explanations, comments, or additional information.
   - Ensure that your output strictly follows the following format and structure:

### Answer's Output Format (Python list):
   [\"<new hypothesis statement>\" (string), \"<explanation for why this new hypothesis statement is not entailed by the premise(s)>\" (string)]

"""
            #print(system_prompt)
            user_content= f"""
### Given Data:
A **Premise(s)** containing one or more legal articles as a foundation:
{input_law["result"]}

An original **Hypothesis Statement** that **is** entailed by the **Premise(s)**:
{input_law["content"]}

Your answer:

"""
        elif input_law["label"]== "N":
            system_prompt= """
You are a legal expert tasked with generating scenarios to test the boundaries of legal entailment. Given the following premise(s) and an original hypothesis statement that is currently not entailed by the premise(s), your task is to **generate a new hypothesis statement that is entailed** by the premise(s).

### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation.
- An original **Hypothesis Statement** that **is not** entailed by the **Premise(s)**.

### Task:
1. Carefully read and analyze the **premise(s)** and the original **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, the **causal relationships** described in the premise(s) and why the original **hypothesis statement** is not entailed by the **premise(s)**.
2. Based on your understanding and the preceding analysis, create a new hypothesis statement that **clearly follows** logically from the premise(s).
   - Ensure the new hypothesis statement strictly follows the scope, conditions, and limitations set by the premise(s).
   - Avoid introducing any new elements or conditions that are not explicitly or implicitly covered by the premise(s).
3. Provide a clear explanation for why your new hypothesis statement is entailed by the premise(s). Be explicit in matching specific parts of the hypothesis to corresponding elements in the premise(s).

### Strict Output Requirements:
   - **Strictly adhere** to the **Answer's Output format** provided below (Python list). **Any additional text or deviation from this format will be considered incorrect**.
   - Do **not** provide any explanations, comments, or additional information.
   - Ensure that your output strictly follows the following format and structure:

### Answer's Output Format (Python list):
   - [\"<new hypothesis statement>\" (string), \"<explanation for why this new hypothesis statement is not entailed by the premise(s)>\" (string)]

"""
            #print(system_prompt)
            user_content= f"""
### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation:
{input_law["result"]}

- An original **Hypothesis Statement** that **is not** entailed by the **Premise(s)**:
{input_law["content"]}

Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer

#### Mistral Model master class
class Mistral_Model:
    def __init__(self, model_name, quantization, cache_dir, temperature, max_tokens):
        os.makedirs(name= cache_dir, exist_ok= True)
        self.temperature= temperature

        print(f"Load model {model_name}")
        if quantization== "8-bit":
            quantization_config= BitsAndBytesConfig(load_in_8bit= True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config= quantization_config,
                torch_dtype="auto",
                cache_dir= cache_dir
            )
            self.max_new_tokens= max_tokens
        elif quantization== "4-bit":
            quantization_config= BitsAndBytesConfig(load_in_4bit= True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config= quantization_config,
                torch_dtype="auto",
                cache_dir= cache_dir
            )
            self.max_new_tokens= max_tokens
        elif quantization== "full":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype="auto",
                cache_dir= cache_dir
            )

            self.max_new_tokens= max_tokens #Default

            self.model.to("cuda")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir= cache_dir) 

    def _generate_with_prompt(self, user_content, system_prompt):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens= self.max_new_tokens,
            temperature= self.temperature,
        )

        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        return self.tokenizer.batch_decode(generated_ids[0], skip_special_tokens=True)

    def data_generation(self, input_law):
        if input_law["label"]== "Y":
            system_prompt= """
You are a legal expert tasked with generating scenarios to test the boundaries of legal entailment. Given the following premise(s) and an original hypothesis statement that is currently entailed by the premise(s), your task is to **generate a new hypothesis statement that is not entailed** by the premise(s).

### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation.
- An original **Hypothesis Statement** that **is** entailed by the **Premise(s)**.

### Task:
1. Carefully read and analyze the **premise(s)** and the original **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, the **causal relationships** described in the premise(s) and why the original **hypothesis statement** is entailed by the **premise(s)**.
2. Based on your understanding and the preceding analysis, create a **new hypothesis statement** that **clearly does not follow** logically from the premise(s).
   - Ensure the new hypothesis statement introduces elements, conditions, or conclusions that are **not explicitly or implicitly supported** by the premise(s).
   - Highlight the specific part(s) of the hypothesis that contradict or are missing in the premise(s).
3. Provide a clear explanation for why your new hypothesis statement is not entailed by the premise(s). Be explicit in identifying the gaps or contradictions between the hypothesis and the premise(s).

### Answer's Output Format:
- Return your answer **strictly** in the following Python list format without any deviation or explanation:
["<new hypothesis statement>","<explanation for why this new hypothesis statement is not entailed>"]

"""
            #print(system_prompt)
            user_content= f"""
### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation:
{input_law["result"]}

- An original **Hypothesis Statement** that **is** entailed by the **Premise(s)**.
{input_law["content"]}

Your answer:

"""
        elif input_law["label"]== "N":
            system_prompt= """
You are a legal expert tasked with generating scenarios to test the boundaries of legal entailment. Given the following premise(s) and an original hypothesis statement that is currently not entailed by the premise(s), your task is to **generate a new hypothesis statement that is entailed** by the premise(s).

### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation.
- An original **Hypothesis Statement** that **is not** entailed by the **Premise(s)**.

### Task:
1. Carefully read and analyze the **premise(s)** and the original **hypothesis statement**. Pay close attention to the **entities**, **context**, **conditions**, the **causal relationships** described in the premise(s) and why the original **hypothesis statement** is not entailed by the **premise(s)**.
2. Based on your understanding and the preceding analysis, create a new hypothesis statement that **clearly follows** logically from the premise(s).
   - Ensure the new hypothesis statement strictly follows the scope, conditions, and limitations set by the premise(s).
   - Avoid introducing any new elements or conditions that are not explicitly or implicitly covered by the premise(s).
3. Provide a clear explanation for why your new hypothesis statement is entailed by the premise(s). Be explicit in matching specific parts of the hypothesis to corresponding elements in the premise(s).

### Answer's Output Format:
- Return your answer **strictly** in the following Python list format without any deviation or explanation:
["<new hypothesis statement>","<explanation for why this new hypothesis statement is entailed>"]

"""
            #print(system_prompt)
            user_content= f"""
### Given Data:
- A **Premise(s)** containing one or more legal articles as a foundation:
{input_law["result"]}

- An original **Hypothesis Statement** that **is not** entailed by the **Premise(s)**:
{input_law["content"]}

Your answer:

"""

        answer= self._generate_with_prompt(user_content= user_content, system_prompt= system_prompt)

        return answer
