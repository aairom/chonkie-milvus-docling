import os
import requests 
import time 
from pathlib import Path
from typing import List, Optional
from datetime import datetime

# Attempt to import pymilvus for real Milvus operations
try:
    from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
    PYMILVUS_INSTALLED = True
except ImportError:
    PYMILVUS_INSTALLED = False
    print("⚠️ pymilvus not installed. Milvus operations will be simulated.")


# Third-party libraries
from chonkie import RecursiveChunker
from chonkie.types import Chunk

# Docling Imports
from docling.document_converter import DocumentConverter, PdfFormatOption 
from docling.datamodel.base_models import InputFormat
# ADDED: Import for pipeline options to control feature loading
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.pipeline.simple_pipeline import SimplePipeline 
# New imports for enhanced PDF processing stability
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline 
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend 


# --- Custom Gemini Embeddings Class (Manual API Call) ---
class GeminiEmbeddings:
    """
    A custom wrapper class to directly interface with the Google GenAI REST API
    for embeddings, bypassing issues with the chonkie AutoEmbeddings class.
    
    This implementation uses manual HTTP calls via 'requests' and relies on the 
    GEMINI_API_KEY environment variable.
    """
    def __init__(self, model: str):
        self.model = model
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self._embedding_dimension = 0 
        self.api_key = os.getenv("GEMINI_API_KEY")
        
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set.")

    @property
    def embedding_dimension(self) -> int:
        """Dynamically returns the dimension after the first embedding call."""
        if self._embedding_dimension == 0:
            self.embed(["test for dimension"])
            if self._embedding_dimension == 0:
                 raise RuntimeError("Embedding dimension could not be determined after dummy call.")
        return self._embedding_dimension

    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings for a list of texts by calling the Gemini API's embedContent endpoint.
        """
        embeddings_vectors = []
        
        for text in texts:
            url = f"{self.base_url}/{self.model}:embedContent?key={self.api_key}"
            payload = {
                "content": {"parts": [{"text": text}]}
            }
            
            try:
                max_retries = 3
                wait_time = 1
                for attempt in range(max_retries):
                    response = requests.post(url, json=payload, timeout=60)
                    
                    if response.status_code == 429 and attempt < max_retries - 1:
                        time.sleep(wait_time)
                        wait_time *= 2
                        continue
                        
                    response.raise_for_status()
                    break 
                
                data = response.json()
                vector = data.get('embedding', {}).get('values', [])
                
                if not vector:
                    raise ValueError(f"Gemini API returned an empty embedding for: '{text[:20]}...'")
                
                embeddings_vectors.append(vector)
                
                if self._embedding_dimension == 0:
                    self._embedding_dimension = len(vector)
                    
            except requests.exceptions.RequestException as e:
                # The 500 Server Error happens here. We catch it and let the outer loop continue.
                raise RuntimeError(f"Gemini API Request Failed for text: '{text[:20]}...'. Error: {e}")

        return embeddings_vectors
# --- End Custom Gemini Embeddings Class ---

# --- Configuration (Gemini & Milvus) ---
INPUT_DIR = Path("./input")
OUTPUT_DIR = Path("./output")

# Milvus Configuration (using environment variables for connection)
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_COLLECTION_NAME = "document_chunks"

# Gemini Configuration
GEMINI_MODEL_ID = "text-embedding-004" 


# --- Milvus Manager Class (Real Implementation) ---
class MilvusManager:
    """
    Manages connection, collection creation, and data insertion into Milvus.
    If pymilvus is not installed, it falls back to simulation mode.
    """
    def __init__(self, collection_name: str, dim: int, host: str, port: str):
        self.collection_name = collection_name
        self.dim = dim
        self.host = host
        self.port = port
        self.collection: Optional[Collection] = None
        self.data_count = 0
        self.is_real_milvus = PYMILVUS_INSTALLED
        
        if self.is_real_milvus:
            print(f"✅ Initialized Milvus Manager for real connection to {host}:{port}")
        else:
            print(f"⚠️ Initialized Milvus Manager in SIMULATION mode.")

    def connect(self):
        """Connects to the Milvus instance or simulates connection."""
        if not self.is_real_milvus:
            print("🔗 Connecting to local Milvus instance (Simulated)...")
            print("🔗 Connection successful (Simulated).")
            return

        try:
            print(f"🔗 Connecting to Milvus at {self.host}:{self.port}...")
            connections.connect(host=self.host, port=self.port)
            print("🔗 Connection successful.")
            self._setup_collection()
            
        except Exception as e:
            print(f"❌ Failed to connect to Milvus: {e}")
            print("❌ Switching to SIMULATION mode.")
            self.is_real_milvus = False
            self.connect() # Call simulation connect
            
    def _setup_collection(self):
        """Creates the collection if it doesn't exist, otherwise loads it."""
        fields = [
            FieldSchema(name="chunk_id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dim)
        ]
        schema = CollectionSchema(fields, description="Chunks from document ingestion pipeline")

        if utility.has_collection(self.collection_name):
            print(f"📂 Collection '{self.collection_name}' already exists. Loading...")
            self.collection = Collection(self.collection_name)
        else:
            print(f"✨ Creating new collection: '{self.collection_name}'...")
            self.collection = Collection(self.collection_name, schema, consistency_level="Strong")
            
            # Create an index for the vector field
            index_params = {
                "metric_type": "COSINE", # Common metric for embeddings
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128}
            }
            self.collection.create_index(
                field_name="embedding", 
                index_params=index_params
            )
            print("✅ Collection created and index applied.")
        
        # Ensure collection is loaded into memory for operations
        self.collection.load()

    def insert_chunks(self, chunks: List[Chunk], embeddings: List[List[float]], source_file: str):
        """Inserts chunks and embeddings into the vector store (real or simulated)."""
        if len(chunks) != len(embeddings):
            raise ValueError("Mismatched number of chunks and embeddings.")
        
        chunk_texts = [c.text for c in chunks]
        source_files = [source_file] * len(chunks)
        
        if self.is_real_milvus and self.collection:
            data = [
                chunk_texts,
                source_files,
                embeddings
            ]
            
            try:
                # Insert the data: [text, source_file, embedding]
                insert_result = self.collection.insert(data)
                self.collection.flush()
                inserted_count = len(insert_result.primary_keys)
                self.data_count += inserted_count
                print(f"   -> Successfully inserted {inserted_count} records into Milvus for {Path(source_file).name}.")
            except Exception as e:
                print(f"   [ERROR] Failed to insert data into Milvus for {Path(source_file).name}: {e}")
        else:
            # Simulation mode
            inserted_count = len(chunks)
            self.data_count += inserted_count
            print(f"   -> Successfully prepared {inserted_count} records from {Path(source_file).name} for storage (Simulated).")


# --- Core Logic ---

def prepare_and_store_documents():
    """Main function to orchestrate reading, conversion (Docling), chunking, embedding, and storage."""
    
    # 1. Setup Environment
    if not INPUT_DIR.exists():
        INPUT_DIR.mkdir()
        print(f"📂 Created input directory: '{INPUT_DIR}'")
        print("\n**Please add your documents (PDF, DOCX, TXT, etc.) to the './input' folder and run again.**\n")
        return

    # Check for Gemini API Key
    if not os.getenv("GEMINI_API_KEY"):
        print("\n" + "="*70)
        print("❌ CRITICAL: GEMINI_API_KEY environment variable is missing.")
        print("Please set your API key using:")
        print("export GEMINI_API_KEY='your-api-key-here'")
        print("="*70 + "\n")
        return

    # Ensure output directory exists and is clean
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"📂 Output directory '{OUTPUT_DIR}' ensured.")

    # Find all files recursively in the input directory
    file_paths: List[Path] = [p for p in INPUT_DIR.rglob('*.*') if p.is_file()]
    
    if not file_paths:
        print("⚠️ No documents found in the './input' directory to process. Exiting.")
        return

    # --- Start Timing ---
    start_time = datetime.now()

    # 2. Initialize Docling DocumentConverter
    
    # Initialize basic pipeline options
    pdf_pipeline_options = PdfPipelineOptions()
    
    # FIX: Revert to StandardPdfPipeline as SimplePipeline is incompatible with 
    # PyPdfiumDocumentBackend (and other non-declarative backends)
    doc_converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                # Using StandardPdfPipeline which is designed to work with PyPdfiumDocumentBackend.
                pipeline_cls=StandardPdfPipeline, 
                # Explicitly define the compatible PyPdfiumDocumentBackend
                backend=PyPdfiumDocumentBackend,
                pipeline_options=pdf_pipeline_options, 
            )
        }
    )
    print("📚 Initialized Docling DocumentConverter for multi-format support (PDF using StandardPdfPipeline and PyPdfiumDocumentBackend).")


    # 3. Initialize Chonkie Components (Gemini)
    try:
        print(f"\n--- Initializing Gemini Embeddings (Custom Provider: {GEMINI_MODEL_ID}) ---")
        embeddings = GeminiEmbeddings(model=GEMINI_MODEL_ID)
        
        print("    -> Generating dummy embedding to determine dimension...")
        embedding_dim = embeddings.embedding_dimension 
        actual_model = GEMINI_MODEL_ID

        if embedding_dim < 100:
             raise ValueError(f"Invalid embedding dimension ({embedding_dim}).")
             
        print(f"✨ Initialized Embeddings Model: {actual_model} (Custom Implementation). Dim: {embedding_dim}")
    
    except Exception as e:
        print(f"❌ Failed to initialize embedding model (Gemini). Error: {e}")
        return

    # Initialize Chunker.
    chunker = RecursiveChunker()
    print("✂️ Initialized Recursive Chunker.")
    
    # 4. Initialize Milvus Connector
    milvus_manager = MilvusManager(
        MILVUS_COLLECTION_NAME, 
        embedding_dim, 
        MILVUS_HOST, 
        MILVUS_PORT
    )
    milvus_manager.connect()

    processed_files_count = 0
    
    # Initialize the list to store per-file processing status BEFORE the loop
    file_reports: List[str] = [] 
    
    # 5. Convert Documents with Docling
    print("\n--- Starting Docling Conversion ---")
    conversion_results = doc_converter.convert_all(file_paths)
    print("--- Docling Conversion Complete ---")

    # 6. Chunk, Embed, and Store Documents
    for res in conversion_results:
        file_name = res.input.file.name
        print(f"\n--- Processing: {file_name} ---")
        
        if res.document is None:
            # Handle Document Conversion Failure (SKIP)
            error_message = res.conversion_error if res.conversion_error else "Unknown conversion error."
            print(f"   [SKIP] Docling failed to convert document: {file_name}. Reason: {error_message}")
            file_reports.append(f"- **{file_name}**: SKIPPED (Docling conversion failed: `{error_message}`).")
            continue
        
        try:
            # Extract content as Markdown text using Docling's export feature
            text_content = res.document.export_to_markdown()
            
            # A. Chunking using Chonkie's RecursiveChunker
            chunks: List[Chunk] = chunker.chunk(text_content)
            print(f"   -> Generated {len(chunks)} chunks.")
            
            # B. Embedding Generation
            chunk_texts = [c.text for c in chunks]
            
            # Handle the 500 API error from before with a secondary try/except
            try:
                embeddings_vectors = embeddings.embed(chunk_texts)
                print(f"   -> Generated {len(embeddings_vectors)} embeddings.")
            except RuntimeError as api_error:
                raise RuntimeError(f"Gemini API Error during embedding: {api_error}")

            
            # C. Storage in Milvus
            # The manager handles both real storage and simulation
            milvus_manager.insert_chunks(chunks, embeddings_vectors, str(res.input.file))
            
            # Update counters and report status for successful ingestion
            processed_files_count += 1
            file_reports.append(f"- **{file_name}**: {len(chunks)} chunks ingested (Milvus Status: {'Real' if milvus_manager.is_real_milvus else 'Simulated'}).")

        except Exception as e:
            # Handle Chunking/Embedding/Storage Failure (ERROR)
            print(f"   [ERROR] Failed to chunk/embed/store {file_name}: {e}")
            file_reports.append(f"- **{file_name}**: ERROR (Chunking/Embedding failed: `{e}`).")

    # --- End Timing and Final Report Construction ---
    end_time = datetime.now()
    total_time = end_time - start_time
    
    # Format timestamp for unique filename
    timestamp_str = start_time.strftime("%Y%m%d_%H%M%S")

    # Construct the final report lines list
    report_lines = [
        f"# Document Ingestion Report (Gemini / {GEMINI_MODEL_ID} via Custom Implementation)",
        f"**Run Timestamp (Start Time):** {start_time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Input Directory:** `{INPUT_DIR.resolve()}`",
        f"**Vector Store Status:** {'REAL Milvus connection' if milvus_manager.is_real_milvus else 'SIMULATION MODE'}",
        f"**Milvus Target:** `{MILVUS_HOST}:{MILVUS_PORT}`",
        f"**Total Files Found**: {len(file_paths)}\n",
        "## Processed Files\n"
    ]
    
    # Add the detailed file reports collected during the loop
    report_lines.extend(file_reports)

    # 7. Final Report Generation in Markdown
    report_lines.append("\n## Final Summary\n")
    report_lines.append(f"- **Total Files Scanned**: {len(file_paths)}")
    report_lines.append(f"- **Total Files Processed (Successfully Ingested)**: {processed_files_count}")
    report_lines.append(f"- **Total Chunks Created**: {milvus_manager.data_count}")
    report_lines.append(f"- **Milvus Collection**: `{MILVUS_COLLECTION_NAME}`")
    report_lines.append(f"- **Total Processing Time**: {total_time}\n")
    report_lines.append("\n---")
    report_lines.append("Note: Documents were pre-processed using **Docling** to handle multi-format input.")

    # Create timestamped filename
    report_filepath = OUTPUT_DIR / f"ingestion_report_{timestamp_str}.md"
    
    with open(report_filepath, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))

    print("\n" + "=" * 60)
    print("🎉 Document Ingestion Pipeline Completed!")
    print(f"⏱️ Total time taken: {total_time}")
    print(f"📝 Report saved to: {report_filepath.resolve()}")
    print(f"💾 Total records stored/prepared: {milvus_manager.data_count}")
    print("=" * 60)

if __name__ == "__main__":
    prepare_and_store_documents()
