# Document Ingestion Pipeline: Docling, Chonkie, Milvus, and Gemini

This project implements a robust and specialized pipeline for processing various document formats, chunking the content, generating high-quality vector embeddings using the Gemini API, and storing the resulting vectors in a Milvus database for a Retrieval-Augmented Generation (RAG) application.

## 1. Project Context and Motivation

It's been a few months now since I first spotted the **Chonkie** project page, thanks to a link that appeared in one of my many tech blog subscriptions. I've been fascinated by its potential ever since, and although I haven't had the chance to commit to a full-scale deployment, I immediately began the process of integrating and testing its features—slowly but surely—to evaluate its capabilities for my complex document handling needs.

My application started life as a very basic proof-of-concept, but as I progressed with my testing and integration, the scope quickly expanded. Moving forward in time with my tests, I added more and more components—tackling everything from robust document conversion with Docling to real-time vector database connectivity with Milvus. The result of this steady, iterative process, and frankly, a lot of debugging and frustrating fails, is what you see now: the sixteenth version of the application.

## 2. Core Architecture and Component Roles

This pipeline is built on five specialized tools working together to achieve reliable document processing and vector storage.

| **Component**                      | **Role in the Pipeline**          | **Description**                                              |
| ---------------------------------- | --------------------------------- | ------------------------------------------------------------ |
| **Docling**                        | **Document Parsing & Conversion** | Handles multi-format files (PDF, DOCX, etc.) and converts them into structured Markdown, managing complex elements like tables and layouts. |
| **Chonkie**                        | **Text Chunking**                 | Uses a `RecursiveChunker` strategy to intelligently split the long, structured text from Docling into smaller, semantically coherent blocks required for effective RAG. |
| **Custom Gemini Embeddings Class** | **Vectorization**                 | A manual implementation using the REST API to generate high-dimensional vectors for each chunk using the `text-embedding-004` model, ensuring compatibility and reliability. |
| **Milvus**                         | **Vector Database**               | The permanent storage layer. It receives the chunks, metadata, and vectors, and creates the necessary indices for lightning-fast similarity search during the RAG retrieval step. |
| **Ollama**                         | **Local LLM Hosting (RAG Phase)** | While not in the ingestion script, Ollama is the intended platform for hosting the final Large Language Model (LLM) that will consume the context retrieved from Milvus to generate grounded answers. |

## 3. Setup and Installation

### Prerequisites

1. **Python 3.8+**
2. **Milvus Instance:** A running Milvus vector database accessible at the specified host and port (default: `localhost:19530`).
3. **Ollama (Optional):** For testing the final RAG generation phase.

### Installation

1. **Clone the repository:**

   ```
   git clone [repository_url]
   cd [project_directory]
   ```

2. **Create a virtual environment and activate it:**

   ```
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. Install dependencies:

   The project relies on specific packages for vector storage (pymilvus), document handling (docling[all]), and chunking (chonkie[all]), plus requests for the custom Gemini API calls.

   ```
   pip install -r requirements.txt
   ```

### Configuration

The application requires setting two environment variables for connection and authorization:

| **Variable**     | **Default Value (in code)** | **Description**                                              |
| ---------------- | --------------------------- | ------------------------------------------------------------ |
| `GEMINI_API_KEY` | None                        | **Required.** Your API key for calling the Gemini API to generate embeddings. |
| `MILVUS_HOST`    | `localhost`                 | The hostname or IP address of your running Milvus instance.  |
| `MILVUS_PORT`    | `19530`                     | The port for the Milvus service.                             |

You can set these variables in your shell:

```
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
export MILVUS_HOST="127.0.0.1"
# export MILVUS_PORT="19530" # Only needed if different from default
```

## 4. Usage

### Directory Structure

The script uses two directories:

1. `./input/`: **(Input)** Place all documents (PDFs, DOCX, TXT, etc.) you wish to ingest here.
2. `./output/`: **(Output)** The final ingestion report file will be saved here.

### Running the Pipeline

Ensure your Milvus instance is running and your environment variables are set.

To run the document ingestion process:

```
python app.py
```

### Output

Upon successful execution, the script will:

1. Connect to Milvus and either load the existing `document_chunks` collection or create a new one.
2. Process all files in the `./input/` directory, converting, chunking, and embedding them.
3. Insert the resulting vectors into the Milvus collection.
4. Print a summary of the run and save a detailed Markdown report to the `./output/` directory (e.g., `ingestion_report_XXXXX.md`).
