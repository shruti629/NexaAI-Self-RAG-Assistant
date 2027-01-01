#  NexaAI – Self-RAG Assistant

**An intelligent company knowledge assistant powered by Self-RAG, LangGraph, Groq, Ollama, and FAISS.**

NexaAI is an AI-powered document question-answering application that allows users to interact with company knowledge through natural language. It retrieves relevant information from company documents, evaluates document relevance, checks answer grounding, and improves responses through an iterative retrieval and query-rewriting process.

Instead of simply retrieving document chunks and generating an answer, NexaAI uses a **Self-RAG workflow** to evaluate whether retrieved information is relevant, whether the generated response is supported by evidence, and whether the answer is useful.

---

##  Key Features

- **Conversational AI:** Ask natural-language questions about company information.
- **PDF-Based Knowledge Retrieval:** Extracts information from company policy, company profile, product, and pricing documents.
- **Self-RAG Architecture:** Evaluates retrieval relevance and generated responses.
- **Document Relevance Grading:** Filters retrieved documents based on their relevance to the user's query.
- **Grounding Verification (IsSUP):** Checks whether the generated answer is supported by retrieved evidence.
- **Answer Usefulness Evaluation (IsUSE):** Evaluates whether the response addresses the user's question.
- **Query Rewriting:** Rewrites queries when the retrieved information is insufficient.
- **Source Attribution:** Displays supporting document names and page references.
- **Execution Transparency:** Provides insights into retrieval, relevance grading, query rewrites, and evaluation stages.
- **Docker Deployment:** Containerized application for consistent deployment.

##  Self-RAG Architecture

NexaAI implements a graph-based Self-RAG pipeline using LangGraph.

### Workflow

1. **User Query:** The user submits a question through the Streamlit interface.
2. **Retrieval Decision:** Determines whether external document retrieval is required.
3. **Document Retrieval:** Searches the FAISS vector index for relevant document chunks.
4. **Document Grading:** Evaluates whether retrieved documents are relevant to the query.
5. **Answer Generation:** Generates a response using the Groq-powered language model.
6. **IsSUP – Grounding Evaluation:** Checks whether the generated answer is supported by the retrieved evidence.
7. **IsUSE – Usefulness Evaluation:** Determines whether the answer adequately addresses the user's question.
8. **Query Rewriting:** If retrieval or answer quality is insufficient, the query can be rewritten and the retrieval process repeated.

The workflow uses conditional graph transitions to determine the next action.

### Architecture Diagram

```mermaid
flowchart TD
    A[User Query] --> B[Retrieval Decision]
    B -->|Retrieval Required| C[FAISS Retriever]
    B -->|No Retrieval Required| H[Answer Generation]
    C --> D[Document Relevance Grading]
    D -->|Relevant Documents| H
    D -->|Not Relevant| E[Query Rewriting]
    E --> C
    H --> I[IsSUP: Grounding Check]
    I -->|Supported| J[IsUSE: Usefulness Check]
    I -->|Not Supported| E
    J -->|Useful| K[Final Answer]
    J -->|Not Useful| E
    K --> L[Answer with Sources]
```

##  Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Programming Language | Python |
| LLM Provider | Groq |
| Language Model Integration | ChatGroq |
| Embedding Model | Ollama – nomic-embed-text |
| Orchestration | LangChain |
| Workflow Management | LangGraph |
| Vector Database | FAISS |
| PDF Processing | PyPDF, PyPDFLoader |
| Text Chunking | RecursiveCharacterTextSplitter |
| Containerization | Docker |
| Deployment | Docker Compose |

##  Project Structure

```text
NexaAI-Self-RAG-Assistant/
│
├── data/
│   ├── Company_Policies.pdf
│   ├── Company_Profile.pdf
│   └── Product_and_Pricing.pdf
│
├── app.py
├── backend.py
├── notebook.ipynb
├── requirements.txt
├── Dockerfile
├── docker_compose.yml
├── .env
├── .gitignore
└── README.md
```

### File Descriptions

- `app.py` – Streamlit frontend and conversational interface.
- `backend.py` – Self-RAG graph, retrieval, grading, and answer-generation logic.
- `data/` – Company knowledge-base PDFs.
- `notebook.ipynb` – Development and experimentation.
- `requirements.txt` – Python dependencies.
- `Dockerfile` – Docker image configuration.
- `docker_compose.yml` – Docker Compose deployment configuration.
- `.env` – Environment variables and API credentials.

##  Knowledge Base Documents

The application expects three PDF documents inside the `data/` directory.

| Document | Description |
|---|---|
| `Company_Policies.pdf` | Company policies, rules, and guidelines |
| `Company_Profile.pdf` | Company background and organizational information |
| `Product_and_Pricing.pdf` | Product details, features, and pricing information |

**Important:** Use the exact filenames because the backend validates their availability during initialization.

##  Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shruti629/NexaAI-Self-RAG-Assistant.git

cd NexaAI-Self-RAG-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from:

https://console.groq.com/keys

### 5. Install and Start Ollama

Download Ollama:

https://ollama.com/download

Pull the embedding model:

```bash
ollama pull nomic-embed-text
```

Verify the model:

```bash
ollama list
```

Make sure the Ollama service is running and accessible at:

```text
http://localhost:11434
```

### 6. Add Company Documents

Place all three required PDF files inside:

```text
data/
```

### 7. Run the Application

```bash
streamlit run app.py
```

Open your browser:

```text
http://localhost:8501
```

---


## Understanding Self-RAG Evaluation

One of the key aspects of NexaAI is its evaluation-based retrieval workflow.

| Evaluation Stage | Purpose |
|---|---|
| Retrieval Decision | Determines whether document retrieval is needed |
| Relevance Grading | Evaluates retrieved document relevance |
| IsSUP | Checks whether the answer is grounded in retrieved evidence |
| IsUSE | Checks whether the generated answer is useful |
| Query Rewriting | Improves the search query when necessary |

This approach aims to reduce irrelevant retrievals and unsupported responses while making the generation process more transparent.

##  Example Questions

Users can ask questions such as:

- What is the company's leave policy?
- What are the company's working hours?
- Tell me about the company.
- What products does the company offer?
- What is the pricing of a particular product?
- What are the company's policies regarding employees?

Responses depend on the information available in the uploaded company documents.



##  Learning Outcomes

Building NexaAI provided practical experience in:

- Designing a Self-RAG architecture.
- Building conditional workflows using LangGraph.
- Integrating LLMs through Groq.
- Generating embeddings using Ollama.
- Implementing semantic search using FAISS.
- Processing and chunking PDF documents.
- Evaluating retrieval relevance and answer grounding.
- Containerizing AI applications with Docker.
- Managing environment variables and deployment configurations.

##  Author

**Shruti Kumari**

Computer Science and Data Analytics | IIT Patna

- GitHub: https://github.com/shruti629
- LinkedIn: https://www.linkedin.com/in/shruti-kumari-a83724286/

##  Support

If you find NexaAI interesting, consider giving this repository a ⭐ on GitHub!

---

**Built with Python, LangChain, LangGraph, Groq, Ollama, FAISS, and Streamlit.**