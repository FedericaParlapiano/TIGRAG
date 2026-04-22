# 😭 TRAGIC: Token-based Retrieval-Augmented Generation via Interconnected Chunks

> **Official repository for the paper:** *TRAGIC: Token-based Retrieval-Augmented Generation via Interconnected Chunks* (Under Review).

![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-Under_Review-orange.svg)

## 📖 Table of Contents
- [Description](#-description)
- [Main Features](#-main-features)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
  - [1. Build the Graph](#1-build-the-token-graph)
  - [2. Run Evaluation](#2-run-evaluation)
- [Citation](#-citation)

## 📝 Description
**TRAGIC** is an advanced Graph-based Retrieval-Augmented Generation pipeline. Instead of relying solely on standard vector similarity, TRAGIC constructs a rich network of interconnected tokens and chunks, leveraging **Personalized PageRank (PPR)** and **BM25** to perform highly accurate, multi-hop document retrieval.

## ✨ Main Features
* **Graph-Based Multi-Hop Retrieval:** connects entities across different documents to answer complex, multi-hop queries.
* **Hybrid Scoring System:** combines exact keyword matching (BM25) with semantic graph traversal (PPR).
* **Highly Optimized:** Features vectorized matrix operations, dynamic chunk pruning, and multiprocessing support to evaluate large datasets efficiently.

## 📂 Project Structure
```text
TRAGIC/
├── tokenrag/                  # Core package
│   ├── config.py              # Default hyperparameters and stopwords
│   ├── nlp_utils.py           # Text processing, tokenization, and Phraser
│   ├── graph_builder.py       # NetworkX graph construction
│   ├── embeddings.py          # Vector embedding wrappers (Ollama, SentenceTransformers)
│   ├── retrieval/             # Retrieval logic (BM25, PPR, Hybrid Retriever)
│   └── evaluation/            # Metrics (Recall@K) and multiprocessing evaluator
│
├── 01_build_graph.py                  # CLI executable scripts
├── 02_run_evaluation.py
├── DataQA/                    # Raw datasets
└── tokens_graphs/             # Output directory for serialized graphs and embeddings
