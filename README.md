# Dynamic vs. Fixed K Reranking in RAG: Optimizing Context for LLMs

## Table of Contents
- [Project Overview](#project-overview)
- [The K-Dilemma in RAG](#the-k-dilemma-in-rag)
- [Experiment Design](#experiment-design)
  - [Synthetic Dataset](#synthetic-dataset)
  - [Models Used](#models-used)
  - [Evaluation Metrics](#evaluation-metrics)
- [Results & Key Findings](#results--key-findings)
- [How to Run This Notebook](#how-to-run-this-notebook)
- [Conclusion](#conclusion)

## Project Overview
This project explores the impact of **Dynamic Context Selection** versus traditional **Fixed-K Context Selection** in Retrieval-Augmented Generation (RAG) systems. Through a comparative experiment, we demonstrate how dynamically adjusting the number of retrieved documents (`K`) for reranking significantly improves efficiency (lower token cost) and precision, without compromising retrieval quality.

## The K-Dilemma in RAG
In RAG pipelines, deciding how many top documents (`K`) to retrieve from a vector store and pass to a Language Model (LLM) for response generation is a critical design choice. A fixed `K` can lead to:
-   **Inefficiency**: Too many irrelevant documents increase token costs and latency for simple queries.
-   **Incompleteness**: Too few documents can miss crucial information for complex or broad queries.

This experiment aims to show that a dynamic approach, where `K` is adjusted based on the relevance scores of reranked documents, offers a superior solution.

## Experiment Design
We built a RAG pipeline to compare two strategies:
1.  **Fixed-K Reranking**: Retrieve an initial set of documents, rerank them, and then always select a fixed number (`final_context_k`) of top documents for the LLM context.
2.  **Dynamic-K Reranking**: Retrieve an initial set of documents, rerank them, and then dynamically select documents based on a relative threshold (e.g., all documents with a reranker score >= 80% of the top score).

### Synthetic Dataset
We generated a synthetic dataset of 100 diverse documents across various categories (factual, debugging, how-to, policy, product, definition). Alongside, 30 queries were created, each with a known answer and type, allowing for systematic evaluation.

### Models Used
-   **Embedding Model (for initial retrieval)**: `SentenceTransformer('all-MiniLM-L6-v2')`
-   **Reranking Model (Cross-Encoder)**: `CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')`
-   **Vector Store**: FAISS (`faiss.IndexFlatL2`)

### Evaluation Metrics
For each query, both systems were evaluated based on:
-   **Accuracy**: Whether the known answer was present in the final context.
-   **Precision**: The proportion of relevant documents in the final context.
-   **Average Token Cost**: An estimate of the average number of tokens passed to the LLM (based on document length).
-   **Average K (Final)**: The average number of documents selected for the final context.
-   **Mean Reciprocal Rank (MRR)**: Measures the ranking quality, focusing on the position of the first relevant document.
-   **Normalized Discounted Cumulative Gain (NDCG)**: Measures overall ranking quality, considering graded relevance.

## Results & Key Findings
Our experiment clearly demonstrated the superiority of the Dynamic-K Reranking approach.

Here's a summary of the aggregated results:

| Metric           | Fixed-K Rerank | Dynamic-K Rerank |
| :--------------- | :------------- | :--------------- |
| Accuracy         | 1.00           | 1.00             |
| Precision        | 0.11           | **0.98**         |
| Avg Token Cost   | 125.17         | **13.00**        |
| Avg K (Final)    | 10.00          | **1.03**         |
| Avg MRR          | 0.98           | 0.98             |
| Avg NDCG         | 0.96           | **0.99**         |

### Visual Summary:



<img width="1589" height="1145" alt="image" src="https://github.com/user-attachments/assets/51bac6bf-205c-41cd-9899-5b421f3a45bf" />



### Key Observations:
-   **Significantly Lower Token Cost**: Dynamic-K reduced the average token cost by almost 90%, directly translating to lower LLM API expenses and faster inference times.
-   **Higher Precision**: Dynamic-K achieved near-perfect precision (0.98), meaning the LLM received a much cleaner, more focused context with minimal irrelevant information.
-   **Maintained or Improved Ranking Quality**: Despite using significantly fewer documents, Dynamic-K maintained comparable MRR and slightly improved NDCG scores, indicating effective selection of the most relevant documents.
-   **Dynamic K Distribution**: The dynamic approach intelligently selected a small `K` (often 1 or 2) when the answer was concentrated, demonstrating its adaptability.

## How to Run This Notebook
To replicate this experiment and explore the code:

1.  **Clone the Repository (if applicable)**:
    ```bash
    git clone [<your-repo-link>](https://github.com/ManoBharathi93/Dynamic-Retriever)
    cd Dynamic-Retriever
    ```
2.  **Open in Google Colab**: Upload the `.ipynb` file to Google Colab or open it directly if it's hosted.
3.  **Install Dependencies**: Run the first code cell to install `faiss-cpu` and `sentence-transformers`.
    ```python
    !pip install faiss-cpu sentence-transformers
    ```
4.  **Execute Cells**: Run all the code cells sequentially. The notebook generates the synthetic data, initializes the vector store and models, runs both fixed-K and dynamic-K evaluation pipelines, and finally displays comparative results and visualizations.

## Conclusion
This experiment underscores the importance of intelligent context management in RAG systems. By moving beyond fixed `K` values to a dynamic selection strategy, we can achieve substantial improvements in efficiency and precision, leading to more robust, cost-effective, and performant LLM applications. It's a critical optimization for anyone building serious RAG solutions.
