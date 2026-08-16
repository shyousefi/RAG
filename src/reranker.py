# from langchain.retrievers import ContextualCompressionRetriever
# from langchain.retrievers.document_compressors import FlashrankRerank

# def get_reranker(retriever, top_n: int = 4):
#     """Wrap a retriever with FlashRank reranker."""
#     compressor = FlashrankRerank(top_n=top_n)
#     return ContextualCompressionRetriever(
#         base_compressor=compressor,
#         base_retriever=retriever
#     )

# New
from langchain.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank


def get_reranker(retriever, top_n: int = 4):
    """Wrap a retriever with FlashRank reranker."""
    
    compressor = FlashrankRerank(
        model="ms-marco-MiniLM-L-12-v2",   # smaller & more stable model
        top_n=top_n
    )
    
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=retriever
    )