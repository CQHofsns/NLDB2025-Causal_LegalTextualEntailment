# About
Source code for the paper: [**Causal Relation-Aware Data Augmentation for Legal Textual Entailment**](https://link.springer.com/chapter/10.1007/978-3-031-97141-9_27) (NLDB 2025)

# Introduction
## COLIEE Competition
The Competition on Legal Information Extraction and Entailment ([COLIEE](https://coliee.org/overview)) is an international event for developing and evaluating AI systems that can retrieve and understand legal documents. It challenges participants to create models for tasks like legal case retrieval, where the AI must find supporting cases for a query case, and entailment, which involves identifying whether a new case's decision is supported by a specific paragraph from another case. The competition uses legal texts like case law and statutes to drive progress in the field of legal informatics.

## Task: Legal Text Entailment
The task is to build an automated Yes/No question answering system for legal bar exam questions. Given a query, the system retrieves relevant Civil Law articles and then determines whether the answer is "Yes" or "No" by analyzing the relationship between the query and the articles, specifically, whether the articles entail the query. 

# Result:
| Year | Method (#original : #augmented data)       | R03 (2022) | R04 (2023) | R05 (2024) |
| ---- | ------------------------------------------ | ---------- | ---------- | ---------- |
| 2022 | KIS2 [ref_relatedwork1]                    | 0.6789 (*) | -          | -          |
| 2022 | HUKB-1 [HUKB2022]                          | 0.6697     | -          | -          |
| 2022 | KIS1 [ref_relatedwork1]                    | 0.6606     | -          | -          |
| 2023 | JNLP3 [JNLP2023]                           | -          | 0.7822 (*) | -          |
| 2023 | JNLP1 [JNLP2023]                           | -          | 0.7525     | -          |
| 2023 | JNLP2 [JNLP2023]                           | -          | 0.7525     | -          |
| 2024 | CAPTAIN 2 [captain2024]                    | -          | -          | 0.8257 (*) |
| 2024 | JNLP1 [ref_coliee2024_summary]             | -          | -          | 0.8165     |
| 2024 | UA_slack [UA2024]                          | -          | -          | 0.7982     |
| 2025 | Our Zero shot (P1) *(no aug. data)*        | 0.7431     | 0.7822     | 0.7798     |
| 2025 | Our Zero shot (P2) *(no aug. data)*        | 0.7890     | 0.7921     | 0.7156     |
| 2025 | Our ensemble models (1:0) *(no aug. data)* | **0.7900** | 0.8218     | 0.8073     |
| 2025 | Our ensemble models (1:2)                  | 0.7706     | **0.8317** | 0.8073     |
| 2025 | Our ensemble models (1:1)                  | 0.7706     | 0.8218     | 0.8257     |
| 2025 | Our ensemble models (1:0.5)                | **0.7900** | 0.8218     | **0.8440** |
