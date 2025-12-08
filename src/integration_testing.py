# import logging
# from document_processor import DocumentProcessor
# from embeddings import EmbeddingGenerator
# from retriever import HybridRetriever
#
# logging.basicConfig(level=logging.INFO)
#
# # Step 1: Load and chunk the PDF using your class
# processor = DocumentProcessor(chunk_size=512, chunk_overlap=50)
# documents = processor.load_documents(paths=['../data/doc1.pdf'])
# chunks = processor.chunk_documents(documents, strategy="fixed")
#
# # Step 2: Embed the chunks by text
# embedder = EmbeddingGenerator(model_name="all-MiniLM-L6-v2", device="cpu")
# chunk_texts = [chunk.text for chunk in chunks]
# embeddings = embedder.encode_batch(chunk_texts, batch_size=32)
#
# # Step 3: Add docs + embeddings to the retriever
# retriever = HybridRetriever(alpha=0.5)
# # This expects a list of dicts that EITHER have a "content" field (what retriever expects)
# # or you could change your retriever code to accept "text" as a fallback.
# # Here we pass as-is for testing.
# docs_for_retriever = []
# for chunk in chunks:
#     d = chunk.to_dict()
#     # d["content"] = d["text"]  # Add "content" manually for retriever compatibility (current state)
#     docs_for_retriever.append(d)
#
# retriever.add_documents(docs_for_retriever, embeddings)
#
# # Step 4: Run a test query (simulate a user question and embedding)
# test_query = "What do we need to do in activity 1 and how long it takes?"
# query_embedding = embedder.encode(test_query)
#
# results = retriever.retrieve(test_query, query_embedding, top_k=3, return_explanations=True)
# for result in results:
#     print("Score:", result["_retriever_score"])
#     print("Chunk:", result["text"][:150])  # Print first 150 chars
#     print("---")

import logging
import os
import sys

# # Add src/ to sys.path for local module imports if needed (when running from project root)
# project_root = os.path.abspath(os.path.dirname(__file__))
# src_dir = os.path.join(project_root, "src")
# if src_dir not in sys.path:
#     sys.path.insert(0, src_dir)

from rag_pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)

def test_rag_pipeline_doc1():
    # Initialize the pipeline for small dev settings
    pipeline = RAGPipeline(
        embedding_model="all-MiniLM-L6-v2",
        llm_model="sshleifer/tiny-gpt2",   # Use tiny model for development!
        llm_device="cpu"
    )

    data_path = os.path.join("../", "data", "doc1.pdf")
    assert os.path.exists(data_path), f"File not found: {data_path}"

    # Ingest documents (runs document processing, chunking, embeddings, retrieval setup)
    pipeline.ingest_documents(paths=[data_path])

    # The user's test query
    query = "What do we need to do in activity 1 and how long it takes?"

    # Get result
    result = pipeline.query(query)

    # Assertions / Prints
    print(f"\nQuery: {query}")
    print(f"Answer: {result['answer']}\n")
    print(f"Sources ({len(result['sources'])}):")
    for s in result['sources']:
        print(f"- Source: {s['source']}\n  Score: {s['retriever_score']:.3f}\n  Excerpt: {s['context'][:100]}...\n")
    print(f"Confidence: {result['confidence']:.2f}")
    print(f"Processing time: {result['processing_time']:.2f} s")
    print(f"\nContext Used (first 200 chars of each):")
    for c in result["context_used"]:
        print(c[:200], "\n---")

    print("\nPipeline Stats:", pipeline.get_stats())

if __name__ == "__main__":
    test_rag_pipeline_doc1()

