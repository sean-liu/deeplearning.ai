import os
import json
import chromadb
from dotenv import load_dotenv
from chromadb.utils.embedding_functions import ChromaBm25EmbeddingFunction

from helper_utils import setup_local_embedding_function


def download_local_bcp_json():
    """
    Downloads the BrowseComp Plus collection from Chroma Cloud and saves it to a local JSON file.
    It retrieves each document's text and metadata in batches, then encodes every document locally
    into a dense and a sparse embedding.

    Returns:
        error_result (None): Returns None if configuration variables are missing or an exception occurs during the download process.
    """
    # Attempt to load environment variables from a .env file
    if not load_dotenv():
        # Set default environment variables if no .env file is found
        os.environ.setdefault('CHROMA_API_KEY', 'your-chroma-api-key-here')
        os.environ.setdefault('CHROMA_TENANT', 'your-chroma-tenant-ID-here')
        os.environ.setdefault('CHROMA_DATABASE', 'your-database-name-here')

    # Retrieve configuration values from the environment
    api_key = os.getenv('CHROMA_API_KEY')
    tenant = os.getenv('CHROMA_TENANT')
    database = os.getenv('CHROMA_DATABASE')

    # Define a list of values considered invalid or unconfigured
    invalid_values = [None, '', 'your-chroma-api-key-here', 'your-chroma-tenant-ID-here', 'your-database-name-here']

    # Identify which required variables are missing or use placeholders
    missing_vars = []
    if api_key in invalid_values: missing_vars.append("CHROMA_API_KEY")
    if tenant in invalid_values: missing_vars.append("CHROMA_TENANT")
    if database in invalid_values: missing_vars.append("CHROMA_DATABASE")

    # Halt execution and notify if the configuration is incomplete
    if missing_vars:
        print("\n" + "!"*60)
        print("CONFIG ERROR: The following variables are missing or incorrect:")
        for var in missing_vars:
            print(f" - {var}")
        print("!"*60 + "\n")

        # Assign the return value to a variable before exiting
        error_result = None
        return error_result

    # Define the target collection and local output filename
    collection_name = 'browse-comp-plus'
    file_name = "bcp_corpus.json"

    # Print the connection initiation message
    print(f"Connecting to Chroma Cloud (Tenant: {tenant}, DB: {database})...")

    try:
        # Initialize the remote Chroma client
        client = chromadb.CloudClient(
            api_key=api_key,
            tenant=tenant,
            database=database
        )

        # Retrieve the collection and determine the total document count
        remote_collection = client.get_collection(name=collection_name)
        total_expected = remote_collection.count()

        # Output connection and collection size details
        print(f"Connected to: {collection_name}")
        print(f"Total documents to download: {total_expected}")
        print("Downloading in batches of 300...")

        # Set up pagination parameters and data storage list
        limit = 300
        offset = 0
        all_bcp_data = []

        # Iterate through the collection in increments of the defined limit
        while offset < total_expected:
            # Print the current batch progress
            print(f"  Fetching records {offset} to {min(offset + limit, total_expected)}...")

            # Fetch a batch of records, taking only the text and metadata the corpus keeps
            results = remote_collection.get(
                limit=limit,
                offset=offset,
                include=["documents", "metadatas"]
            )

            # Extract IDs from the result set
            ids = results.get("ids", [])
            batch_size = len(ids)

            # Exit loop if no more records are returned
            if batch_size == 0:
                break

            # Process each record in the current batch
            for i in range(batch_size):
                # Safely handle metadata retrieval
                meta_list = results.get("metadatas")
                meta = dict(meta_list[i]) if (meta_list is not None and meta_list[i] is not None) else {}

                # Safely handle document text retrieval
                doc_list = results.get("documents")
                doc_text = doc_list[i] if (doc_list is not None and doc_list[i] is not None) else ""

                # Leave the remote sparse vector out of the metadata
                meta.pop("sparse_embedding", None)

                # Append the record's text and metadata
                all_bcp_data.append({
                    "docid": ids[i],
                    "text": doc_text,
                    "metadata": meta,
                })

            # Update the offset for the next batch request
            offset += limit

        # Collect the text of every downloaded record for encoding
        texts = [record["text"] for record in all_bcp_data]

        # Load the embedding function the lab searches with
        print(f"\nEncoding {len(texts)} documents with the local embedding model...")
        local_ef = setup_local_embedding_function()

        # Encode every document into a dense vector in one batch
        dense_embeddings = local_ef(texts)
        print("  Dense embeddings ready.")

        # Encode every document into a sparse vector with the same BM25 encoder the search uses
        sparse_embeddings = ChromaBm25EmbeddingFunction()(texts)
        print("  Sparse embeddings ready.")

        # Attach both embeddings to each record as JSON serializable lists
        for record, dense_vector, sparse_vector in zip(all_bcp_data, dense_embeddings, sparse_embeddings):
            # Convert the dense vector to a standard list
            record["dense_embedding"] = (
                dense_vector.tolist() if hasattr(dense_vector, "tolist") else list(dense_vector)
            )

            # Read the term indices and weights held by the sparse vector
            indices = sparse_vector.indices if hasattr(sparse_vector, "indices") else sparse_vector["indices"]
            values = sparse_vector.values if hasattr(sparse_vector, "values") else sparse_vector["values"]

            # Convert the sparse vector to a standard dictionary of lists
            record["sparse_embedding"] = {
                "indices": indices.tolist() if hasattr(indices, "tolist") else list(indices),
                "values": values.tolist() if hasattr(values, "tolist") else list(values),
            }

        # Write the aggregated data to a JSON file
        with open(file_name, "w", encoding="utf-8") as f:
            json.dump(all_bcp_data, f, indent=2, ensure_ascii=False)

        # Print success message after saving
        print(f"\nSuccessfully downloaded {len(all_bcp_data)} documents and saved to {file_name}!")

    except Exception as e:
        # Catch and display exceptions occurring during the download process
        print(f"An error occurred during download: {e}")

        # Assign the return value to a variable before exiting
        error_result = None
        return error_result
