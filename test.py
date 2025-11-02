from ingestion.embedderAlt import create_embedder
import asyncio

async def test():
    embedder = create_embedder()
    emb = await embedder.embed_query("NeuralFlow AI")
    print(len(emb), emb[:5])

asyncio.run(test())
