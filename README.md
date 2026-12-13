# 🤖 Customer Support AI Pipeline

An end-to-end customer support chatbot built with PyTorch and Hugging Face Transformers. It combines intent routing, category-filtered Retrieval-Augmented Generation (RAG), confidence thresholding, and LLM response generation.

## 🗺️ Architecture

`User Query` ➡️ **Router (DistilBERT)** ➡️ **Filtered RAG (MiniLM)** ➡️ **Threshold (`0.5`)** ➡️ **Generator (Qwen)** ➡️ `Response`

| Stage | Model | Role |
| :--- | :--- | :--- |
| **1. Router** | `distilbert-base-uncased` | Fine-tuned sequence classifier to route queries into 11 support categories (`ORDER`, `REFUND`, `INVOICE`, etc.). |
| **2. Filtered RAG** | `all-MiniLM-L6-v2` | Computes cosine similarity only within the predicted category's pre-computed embeddings. |
| **3. Guardrail** | Similarity Threshold (`0.5`) | Filters out-of-domain queries and forwards them to a human operator without invoking the LLM. |
| **4. Generator** | `Qwen/Qwen2.5-1.5B-Instruct` | Generates concise answers strictly grounded in the retrieved context. |

## 📊 Dataset
Trained and indexed on a 2,500-sample subset of the [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

## 🚀 Usage
Open `customer_support_pipeline.ipynb` in Google Colab (GPU runtime recommended) and run the cells sequentially.

```python
# In-domain query
ask_bot("I want to cancel my order")
# -> Routes to ORDER, retrieves context, generates concise cancellation steps.

# Out-of-domain query
ask_bot("What is the weather in Baku?")
# -> Score < 0.5 -> "You are being forwarded to an operator."
