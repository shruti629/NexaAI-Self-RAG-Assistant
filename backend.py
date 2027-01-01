import os
from typing import List, TypedDict, Literal

from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END



# ============================================================
# State and structured output schemas
# ============================================================
class State(TypedDict):
    question: str
    retrieval_query: str
    rewrite_tries: int
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]
    retries: int
    isuse: Literal["useful", "not_useful"]
    use_reason: str


class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ..., description="True if company documents are needed to answer reliably."
    )


class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ..., description="True if the document discusses the same entity or topic."
    )


class IsSUPDecision(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(default_factory=list)


class IsUSEDecision(BaseModel):
    isuse: Literal["useful", "not_useful"]
    reason: str = Field(..., description="Short reason in one line.")


class RewriteDecision(BaseModel):
    retrieval_query: str = Field(
        ..., description="A concise query optimized for internal company PDF retrieval."
    )


# ============================================================
# Load documents and create the retriever
# ============================================================
def build_retriever(documents_dir: str = "data"):
    """Load the company PDFs, accepting either the project or data directory."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    supplied_path = documents_dir if os.path.isabs(documents_dir) else os.path.join(base_dir, documents_dir)
    supplied_path = os.path.normpath(supplied_path)

    filenames = [
        "Company_Policies.pdf",
        "Company_Profile.pdf",
        "Product_and_Pricing.pdf",
    ]

    # Support old callers that accidentally pass ...\\data\\data.
    candidates = [supplied_path]
    if os.path.basename(supplied_path).lower() == "data":
        candidates.append(os.path.dirname(supplied_path))
    candidates.extend([os.path.join(base_dir, "data"), base_dir])

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        normalized = os.path.normcase(os.path.abspath(candidate))
        if normalized not in seen:
            seen.add(normalized)
            unique_candidates.append(candidate)

    documents_path = next(
        (candidate for candidate in unique_candidates
         if all(os.path.isfile(os.path.join(candidate, name)) for name in filenames)),
        supplied_path,
    )

    paths = [os.path.join(documents_path, name) for name in filenames]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        searched = "\\n".join(os.path.abspath(path) for path in paths)
        raise FileNotFoundError(
            "Required PDF files were not found. Put all three PDFs directly in "
            f"'{os.path.abspath(documents_path)}'. Checked these paths:\\n{searched}"
        )

    docs = []
    for path in paths:
        docs.extend(PyPDFLoader(path).load())

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=150,
    ).split_documents(docs)

    if not chunks:
        raise ValueError("No text could be extracted from the supplied PDF documents.")

    embeddings = OllamaEmbeddings(model="nomic-embed-text",base_url="http://host.docker.internal:11434")
    vector_store = FAISS.from_documents(chunks, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    return retriever, len(docs), len(chunks)


def build_self_rag_graph(documents_dir: str = "data"):
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError("GROQ_API_KEY is not configured.")

    retriever, page_count, chunk_count = build_retriever(documents_dir)
    llm = ChatGroq(model="qwen/qwen3.8-27b")

    # 1. Decide whether retrieval is required.
    decide_retrieval_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Decide whether company-document retrieval is needed. Return should_retrieve "
         "as a boolean. Use true for specific facts from company documents. Use false "
         "for general explanations or definitions. If unsure, choose true."),
        ("human", "Question: {question}"),
    ])
    should_retrieve_llm = llm.with_structured_output(RetrieveDecision)

    def decide_retrieval(state: State):
        decision = should_retrieve_llm.invoke(
            decide_retrieval_prompt.format_messages(question=state["question"])
        )
        return {"need_retrieval": decision.should_retrieve}

    def route_after_decide(state: State):
        return "retrieve" if state["need_retrieval"] else "generate_direct"

    # 2. Answer general questions without company-document retrieval.
    direct_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Answer using general knowledge. If the question requires specific company "
         "information, say you do not know based on general knowledge."),
        ("human", "{question}"),
    ])

    def generate_direct(state: State):
        response = llm.invoke(
            direct_prompt.format_messages(question=state["question"])
        )
        return {"answer": response.content}

    # 3. Retrieve candidate document chunks.
    def retrieve(state: State):
        query = state.get("retrieval_query") or state["question"]
        return {"docs": retriever.invoke(query)}

    # 4. Grade document relevance.
    relevance_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Judge document relevance at a topic level. A document is relevant if it "
         "discusses the same entity or topic area as the question; it need not contain "
         "the exact answer. HR policies are relevant to HR questions, pricing documents "
         "to billing questions, and company profiles to culture or strategy questions. "
         "When unsure, return true. Do not judge whether it fully answers the question."),
        ("human", "Question:\n{question}\n\nDocument:\n{document}"),
    ])
    relevance_llm = llm.with_structured_output(RelevanceDecision)

    def grade_documents(state: State):
        relevant = []
        for doc in state.get("docs", []):
            decision = relevance_llm.invoke(
                relevance_prompt.format_messages(
                    question=state["question"],
                    document=doc.page_content,
                )
            )
            if decision.is_relevant:
                relevant.append(doc)
        return {"relevant_docs": relevant}

    def route_after_relevance(state: State):
        return (
            "generate_from_context"
            if state.get("relevant_docs")
            else "no_answer_found"
        )

    # 5. Generate an answer from relevant document context.
    generation_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a company-document assistant. Answer using the supplied internal "
         "company-document context. Do not invent company-specific facts. If the "
         "context does not contain the answer, clearly say so."),
        ("human", "Question:\n{question}\n\nContext:\n{context}"),
    ])

    def generate_from_context(state: State):
        context = "\n\n---\n\n".join(
            doc.page_content for doc in state.get("relevant_docs", [])
        ).strip()

        if not context:
            return {
                "answer": "I couldn't find relevant information in the company documents.",
                "context": "",
            }

        response = llm.invoke(
            generation_prompt.format_messages(
                question=state["question"],
                context=context,
            )
        )
        return {"answer": response.content, "context": context}

    def no_answer_found(state: State):
        return {
            "answer": (
                "I couldn't find a sufficiently relevant answer in the company documents. "
                "Please try rephrasing your question."
            ),
            "context": "",
            "relevant_docs": [],
        }

    # 6. IsSUP: verify whether the answer is supported by the context.
    issup_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Verify whether the ANSWER is supported by the CONTEXT. Return issup and "
         "evidence. issup must be fully_supported, partially_supported, or no_support. "
         "fully_supported means every meaningful claim is explicitly supported. "
         "partially_supported means core facts are supported but some interpretation "
         "is not explicit. no_support means key claims are unsupported or unrelated. "
         "Be strict. Give up to 3 short direct quotes from CONTEXT as evidence. "
         "Do not use outside knowledge."),
        ("human", "Question:\n{question}\n\nAnswer:\n{answer}\n\nContext:\n{context}"),
    ])
    issup_llm = llm.with_structured_output(IsSUPDecision)

    def verify_support(state: State):
        decision = issup_llm.invoke(
            issup_prompt.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
                context=state.get("context", ""),
            )
        )
        return {"issup": decision.issup, "evidence": decision.evidence}

    MAX_SUPPORT_REVISIONS = 10

    def route_after_issup(state: State):
        if state.get("issup") == "fully_supported":
            return "is_use"
        if state.get("retries", 0) >= MAX_SUPPORT_REVISIONS:
            return "is_use"
        return "revise_answer"

    revise_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Revise the answer using ONLY the supplied context. Output concise bullet "
         "points containing claims directly supported by the context. Do not add "
         "unsupported facts or outside knowledge. If no answer is supported, say so."),
        ("human", "Question:\n{question}\n\nCurrent answer:\n{answer}\n\nContext:\n{context}"),
    ])

    def revise_answer(state: State):
        response = llm.invoke(
            revise_prompt.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
                context=state.get("context", ""),
            )
        )
        return {
            "answer": response.content,
            "retries": state.get("retries", 0) + 1,
        }

    # 7. IsUSE: determine whether the answer addresses the question.
    isuse_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Judge whether the answer actually addresses the user's question. Return "
         "isuse as useful or not_useful and a short reason. Useful means it directly "
         "answers the question. Not_useful means generic, off-topic, or only related "
         "background. Do not re-check grounding; IsSUP already did that."),
        ("human", "Question:\n{question}\n\nAnswer:\n{answer}"),
    ])
    isuse_llm = llm.with_structured_output(IsUSEDecision)

    def evaluate_usefulness(state: State):
        decision = isuse_llm.invoke(
            isuse_prompt.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
            )
        )
        return {"isuse": decision.isuse, "use_reason": decision.reason}

    # 8. Rewrite the query when the answer is not useful.
    rewrite_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Rewrite the user's question into a concise query optimized for vector retrieval "
         "over internal company PDFs. Keep it to 6-16 words, preserve key entities, add "
         "high-signal policy, pricing or company keywords, remove filler, and do not "
         "answer. Return the retrieval_query field."),
        ("human",
         "Question:\n{question}\n\nPrevious retrieval query:\n{retrieval_query}\n\n"
         "Previous answer:\n{answer}"),
    ])
    rewrite_llm = llm.with_structured_output(RewriteDecision)

    def rewrite_question(state: State):
        decision = rewrite_llm.invoke(
            rewrite_prompt.format_messages(
                question=state["question"],
                retrieval_query=state.get("retrieval_query", ""),
                answer=state.get("answer", ""),
            )
        )
        return {
            "retrieval_query": decision.retrieval_query,
            "rewrite_tries": state.get("rewrite_tries", 0) + 1,
            "docs": [],
            "relevant_docs": [],
            "context": "",
            "answer": "",
            "evidence": [],
            "retries": 0,
        }

    MAX_QUERY_REWRITES = 3

    def route_after_usefulness(state: State):
        if state.get("isuse") == "useful":
            return "end"
        if state.get("rewrite_tries", 0) >= MAX_QUERY_REWRITES:
            return "no_answer_found"
        return "rewrite_question"

    # Assemble graph.
    workflow = StateGraph(State)

    workflow.add_node("decide_retrieval", decide_retrieval)
    workflow.add_node("generate_direct", generate_direct)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate_from_context", generate_from_context)
    workflow.add_node("no_answer_found", no_answer_found)
    workflow.add_node("verify_support", verify_support)
    workflow.add_node("revise_answer", revise_answer)
    workflow.add_node("evaluate_usefulness", evaluate_usefulness)
    workflow.add_node("rewrite_question", rewrite_question)

    workflow.add_edge(START, "decide_retrieval")
    workflow.add_conditional_edges(
        "decide_retrieval",
        route_after_decide,
        {
            "retrieve": "retrieve",
            "generate_direct": "generate_direct",
        },
    )
    workflow.add_edge("generate_direct", END)
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_relevance,
        {
            "generate_from_context": "generate_from_context",
            "no_answer_found": "no_answer_found",
        },
    )
    workflow.add_edge("generate_from_context", "verify_support")
    workflow.add_conditional_edges(
        "verify_support",
        route_after_issup,
        {
            "is_use": "evaluate_usefulness",
            "revise_answer": "revise_answer",
        },
    )
    workflow.add_edge("revise_answer", "verify_support")
    workflow.add_conditional_edges(
        "evaluate_usefulness",
        route_after_usefulness,
        {
            "end": END,
            "rewrite_question": "rewrite_question",
            "no_answer_found": "no_answer_found",
        },
    )
    workflow.add_edge("rewrite_question", "retrieve")
    workflow.add_edge("no_answer_found", END)

    return workflow.compile(), page_count, chunk_count


def create_initial_state(question: str) -> State:
    """Create a fresh graph state for one user question."""
    return {
        "question": question,
        "retrieval_query": "",
        "rewrite_tries": 0,
        "need_retrieval": False,
        "docs": [],
        "relevant_docs": [],
        "context": "",
        "answer": "",
        "issup": "no_support",
        "evidence": [],
        "retries": 0,
        "isuse": "not_useful",
        "use_reason": "",
    }
