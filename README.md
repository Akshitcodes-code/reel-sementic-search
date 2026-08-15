# Reel Semantic Search Backend

A multimodal semantic search API for short videos (like Instagram Reels / YouTube Shorts) that combines speech-to-text, object detection, and hybrid ranking to enable natural language video search.

## Features

- **Multimodal Extraction**: ASR (speech-to-text), OCR (on-screen text), object detection
- **Hybrid Ranking**: Combines semantic similarity, keyword matching, and literal overlap
- **Fast Search**: FAISS vector search + BM25 lexical search
- **RESTful API**: Clean HTTP endpoints with automatic OpenAPI documentation
- **Video Streaming**: HTTP range request support for proper video seeking
- **Auto-generated Thumbnails**: JPEG thumbnails created during ingestion

## Quick Start

### Prerequisites

- Python 3.10+ (tested with 3.14)
- ~500MB disk space for models and dependencies

### Installation

1. Clone or navigate to the project directory:
```bash
cd reel-semantic-search-backend
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Set up environment variables for LLM explanations:
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY if you want AI-generated explanations
```

### Running the Server

Start the FastAPI server:
```bash
python main.py
```

The server will start on `http://localhost:8000`

- API Documentation: `http://localhost:8000/docs` (Swagger UI)
- Alternative docs: `http://localhost:8000/redoc` (ReDoc)

## Usage

### 1. Add Videos

Place your video files in the `data/videos/` directory. Supported formats:
- MP4, AVI, MOV, MKV, WEBM

Example:
```bash
# Copy videos to the data directory
cp /path/to/your/videos/*.mp4 data/videos/
```

### 2. Ingest Videos

Process all videos and build search indexes:

```bash
curl -X POST http://localhost:8000/ingest/batch
```

Response:
```json
{
  "videos_processed": 5,
  "videos_failed": [],
  "time_taken_seconds": 45.2
}
```

This will:
- Extract transcripts using faster-whisper
- Detect objects using YOLOv8n
- Generate thumbnails
- Build FAISS and BM25 indexes
- Save everything to disk for fast startup

### 3. Search Videos

Search using natural language queries:

```bash
curl "http://localhost:8000/search?q=cooking pasta&top_k=5"
```

Response:
```json
{
  "query": "cooking pasta",
  "results": [
    {
      "video_id": "video1",
      "final_score": 0.913,
      "vector_score": 0.962,
      "bm25_score": 0.943,
      "why_matched": "Mentions topic in spoken dialogue",
      "thumbnail_url": "/thumbnail/video1",
      "video_url": "/video/video1",
      "duration_seconds": 15.0
    }
  ],
  "took_ms": 45
}
```

### 4. Access Media

Stream videos:
```bash
curl http://localhost:8000/video/video1 --output video.mp4
```

Get thumbnails:
```bash
curl http://localhost:8000/thumbnail/video1 --output thumbnail.jpg
```

## Frontend Integration

### API Endpoints

#### 1. Health Check
Check if the backend is running and indexes are loaded.

**Endpoint**: `GET /health`

**Response**:
```json
{
  "status": "ok",
  "index_loaded": true,
  "videos_indexed": 5
}
```

**Example**:
```bash
curl http://localhost:8000/health
```

---

#### 2. Batch Ingestion
Process all videos in `data/videos/` and build search indexes.

**Endpoint**: `POST /ingest/batch`

**Response**:
```json
{
  "videos_processed": 5,
  "videos_failed": ["problematic_video.mp4"],
  "time_taken_seconds": 45.2
}
```

**Example**:
```bash
curl -X POST http://localhost:8000/ingest/batch
```

**Notes**:
- Processes all videos in `data/videos/`
- Generates thumbnails in `data/thumbnails/`
- Saves indexes to `backend/index_store/`
- Only needs to be run once (unless videos are added/removed)

---

#### 3. Search
Search for videos using the hybrid ranking pipeline.

**Endpoint**: `GET /search`

**Query Parameters**:
- `q` (required): Search query string
- `top_k` (optional, default=10): Number of results to return (1-50)

**Response**:
```json
{
  "query": "cooking pasta",
  "results": [
    {
      "video_id": "video1",
      "final_score": 0.913,
      "vector_score": 0.962,
      "bm25_score": 0.943,
      "why_matched": "Mentions topic in spoken dialogue",
      "thumbnail_url": "/thumbnail/video1",
      "video_url": "/video/video1",
      "duration_seconds": 15.0
    }
  ],
  "took_ms": 45
}
```

**Example**:
```bash
curl "http://localhost:8000/search?q=cooking pasta&top_k=5"
```

**Notes**:
- `final_score`: Combined hybrid score (0-1), higher is better
- `vector_score`: Semantic similarity from embeddings (0-1)
- `bm25_score`: Lexical keyword matching score (0-1)
- `why_matched`: One-line explanation (AI or rule-based)
- `thumbnail_url` and `video_url`: Relative URLs to media endpoints

---

#### 4. Video Streaming
Stream a video file with HTTP range request support.

**Endpoint**: `GET /video/{video_id}`

**Response**: Video file (MP4) with proper MIME type

**Example**:
```bash
# Direct download
curl http://localhost:8000/video/video1 --output video.mp4

# Use in HTML5 video player
<video controls>
  <source src="http://localhost:8000/video/video1" type="video/mp4">
</video>
```

**Notes**:
- Supports HTTP range requests for seeking in video players
- Video ID is the filename without extension (e.g., "video1" for "video1.mp4")
- Returns 404 if video not found

---

#### 5. Thumbnail
Get a JPEG thumbnail for a video.

**Endpoint**: `GET /thumbnail/{video_id}`

**Response**: JPEG image

**Example**:
```bash
curl http://localhost:8000/thumbnail/video1 --output thumbnail.jpg

# Use in HTML
<img src="http://localhost:8000/thumbnail/video1" alt="Video thumbnail">
```

**Notes**:
- Thumbnails are auto-generated during ingestion
- Size: 320x180 pixels (16:9 aspect ratio)
- Returns 404 if thumbnail not found

---

#### 6. API Documentation
Interactive API documentation (Swagger UI).

**Endpoint**: `GET /docs`

**Response**: Interactive HTML documentation

**Example**:
```bash
# Open in browser
open http://localhost:8000/docs
```

**Notes**:
- Try out endpoints directly from the browser
- See request/response schemas
- Test with different parameters

## Architecture

### Pipeline Flow

1. **Ingestion** (`POST /ingest/batch`):
   - For each video in `data/videos/`:
     - Extract frames and duration
     - Transcribe audio (faster-whisper)
     - Detect objects (YOLOv8n)
     - Extract OCR text (EasyOCR - currently stubbed)
     - Generate thumbnail
   - Combine all data into searchable documents
   - Build FAISS vector index
   - Build BM25 lexical index
   - Save everything to disk

2. **Search** (`GET /search`):
   - Embed query using sentence-transformers
   - Stage 1: Vector search (FAISS) → top 20 candidates
   - Stage 2: Hybrid re-ranking:
     - Vector similarity score (60%)
     - BM25 lexical score (25%)
     - Keyword overlap bonus (15%)
   - Return top_k results with explanations

### Hybrid Ranking

The search uses a two-stage ranking pipeline:

- **Stage 1**: Fast vector retrieval to get candidates
- **Stage 2**: Precise hybrid scoring for final ranking

The hybrid score combines:
- **Vector similarity**: Semantic meaning understanding
- **BM25**: Exact keyword matching
- **Keyword bonus**: Literal term overlap (transcript > OCR > objects)

This ensures both semantic understanding and exact keyword matching are considered.

## Development

### Testing the Pipeline

Test the extraction pipeline on a single video:

```bash
python test_pipeline.py data/videos/your_video.mp4
```

This will show you the combined text output and extraction results.

### Testing the Ranking System

Test the hybrid ranking with sample data:

```bash
python test_ranking.py
```

This runs 3 test queries and shows the ranking scores.

### Project Structure

```
reel-semantic-search-backend/
├── backend/
│   ├── extract/          # Video processing
│   ├── asr/              # Speech-to-text
│   ├── ocr/              # Text extraction (stubbed)
│   ├── objects/          # Object detection
│   ├── ranking/          # Hybrid ranking logic
│   ├── vector_index.py   # FAISS vector search
│   ├── bm25_index.py     # BM25 lexical search
│   └── document_combiner.py  # Combine extraction results
├── data/
│   ├── videos/           # Put your videos here
│   └── thumbnails/       # Auto-generated thumbnails
├── backend/index_store/  # Saved indexes
├── main.py               # FastAPI application
├── test_pipeline.py      # Pipeline testing script
├── test_ranking.py       # Ranking testing script
├── requirements.txt      # Python dependencies
├── NOTES.md             # Implementation details
└── README.md            # This file
```

## Configuration

### Tuning Ranking Weights

Edit the weights in `backend/ranking/ranking.py`:

```python
WEIGHTS = {
    "vector": 0.6,          # Semantic similarity
    "bm25": 0.25,           # Keyword matching
    "keyword_bonus": 0.15   # Literal overlap
}
```

### Enabling Real OCR

OCR is currently stubbed for performance. To enable:

1. Edit `backend/ocr/text_extractor.py`
2. Set `use_stub=False` in `OCRTextExtractor` initialization
3. Be prepared for slower processing

### CORS Configuration

CORS is currently enabled for all origins (development mode). For production:

Edit `main.py` and restrict origins:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-frontend-domain.com"],  # Restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

## Troubleshooting

### "Index not loaded" error
Run the ingestion endpoint first: `curl -X POST http://localhost:8000/ingest/batch`

### Slow processing
- Use shorter videos for testing
- The faster-whisper tiny model is optimized for speed
- OCR is stubbed by default for performance

### Out of memory
- Process videos in smaller batches
- Close other applications while processing

### Dependencies not installing
- Ensure Python 3.10+ is installed
- Try: `pip install --upgrade pip`
- Some packages may require C++ build tools

## Performance Notes

- **Processing time**: ~10-30 seconds per video (CPU-only)
- **Search time**: ~50-100ms per query
- **Model sizes**: 
  - faster-whisper tiny: ~40MB
  - YOLOv8n: ~6MB
  - sentence-transformers: ~80MB
- **Index size**: ~1-5MB per 100 videos

## License

This project is provided as-is for educational and development purposes.

## Support

For implementation details, see `NOTES.md`.

For API testing, use the interactive docs at `http://localhost:8000/docs`.
