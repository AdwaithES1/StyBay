import os 
from dotenv import load_dotenv
from supabase import create_client
from pinecone import Pinecone
import torch

from text_embedding import get_user_text_embedding

#loading env files
load_dotenv("environment/supabase/env")
load_dotenv("environment/pinecone/.env")

#reading env variables
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_ANON_KEY")

PINECONE_API_KEY = os.getenv("PINECONE_API")
PINECONE_INDEX_NAME = os.getenv("INDEX")

#initializing supabase
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

#initializing pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)

def search_pinecone(embedding, top_k=10):
    vector = embedding.cpu().numpy().tolist()

    result = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=True
    )

    return result["matches"]


def fetch_products_from_supabase(product_ids):
    response = (
        supabase
        .table("products")
        .select("*")
        .in_("product_id", product_ids)
        .execute()
    )

    return response.data

def reorder_products(products, ordered_ids):
    product_map = {p["product_id"]: p for p in products}
    return [product_map[pid] for pid in ordered_ids if pid in product_map]

if __name__ == "__main__":

    while True:
        user_input = input("\nEnter fashion query (or 'exit'): ").strip()

        if user_input.lower() == "exit":
            print("Exiting search.")
            break

        #Rewrite and embed
        result = get_user_text_embedding(user_input)
        rewritten_text = result["rewritten_text"]
        embedding = result["embedding"]

        

        print("\nRewritten query:")
        print(rewritten_text)

        print("\nEmbedding check:")
        print("Shape:", embedding.shape)
        print("Norm:", torch.norm(embedding).item())

        #Pinecone search
        matches = search_pinecone(embedding, top_k=10)

        if not matches:
            print("No results found.")
            continue

        product_ids = [m["id"] for m in matches]

        #Fetch product details
        products = fetch_products_from_supabase(product_ids)

        #Reorder according to similarity
        ordered_products = reorder_products(products, product_ids)

        #Display results
        print("\nTop results:\n")
        for p in ordered_products:
            print(f"- {p.get('title')} | ₹{p.get('price')} | {p.get('product_url')}")
