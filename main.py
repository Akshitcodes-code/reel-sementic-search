"""
FastAPI application for the reel semantic search backend.
Provides HTTP endpoints for video ingestion, search, and serving.
"""

import os
import time
import logging
from pathlib import Path
from typing import List, Optional, Dict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Import backend modules
from backend.document_combiner import DocumentCombiner
from backend.extract.video_extractor import VideoExtractor
from backend.vector_index import VectorIndex, get_vector_index
from backend.bm25_index import BM25Index, get_bm25_index
from backend.ranking.ranking import rank, explain_match

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Paths
DATA_DIR = Path("data")
VIDEOS_DIR = DATA_DIR / "videos"
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
INDEX_STORE_DIR = Path("backend/index_store")

# Ensure directories exist
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
INDEX_STORE_DIR.mkdir(parents=True, exist_ok=True)

# Global state for indexes and documents
documents: Dict[str, Dict] = {}
vector_index: Optional[VectorIndex] = None
bm25_index: Optional[BM25Index] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - load indexes on startup."""
    # Startup
    logger.info("Starting up application...")
    global vector_index, bm25_index, documents
    
    # Try to load existing indexes
    try:
        if (INDEX_STORE_DIR / "vector_metadata.pkl").exists():
            logger.info("Loading existing vector index...")
            vector_index = get_vector_index()
            vector_index.load(str(INDEX_STORE_DIR))
            logger.info(f"Vector index loaded: {vector_index.get_index_size()} documents")
        
        if (INDEX_STORE_DIR / "bm25_metadata.pkl").exists():
            logger.info("Loading existing BM25 index...")
            bm25_index = get_bm25_index()
            bm25_index.load(str(INDEX_STORE_DIR))
            logger.info(f"BM25 index loaded: {bm25_index.get_index_size()} documents")
        
        # Load documents metadata if available
        docs_path = INDEX_STORE_DIR / "documents.pkl"
        if docs_path.exists():
            import pickle
            with open(docs_path, "rb") as f:
                documents = pickle.load(f)
            logger.info(f"Loaded {len(documents)} document metadata")
    
    except Exception as e:
        logger.warning(f"Could not load existing indexes: {e}")
        logger.info("Starting with empty indexes (run /ingest/batch to build)")
    
    yield
    
    # Shutdown
    logger.info("Shutting down application...")


# Create FastAPI app
app = FastAPI(
    title="Reel Semantic Search API",
    description="Multimodal semantic search API for short videos using ASR, OCR, object detection, and hybrid ranking",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware (IMPORTANT: Restrict origins before production deployment)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins during development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models for request/response
class SearchResponse(BaseModel):
    """Response model for search endpoint."""
    query: str
    results: List[Dict]
    took_ms: int


class IngestResponse(BaseModel):
    """Response model for ingest endpoint."""
    videos_processed: int
    videos_failed: List[str]
    time_taken_seconds: float


class HealthResponse(BaseModel):
    """Response model for health endpoint."""
    status: str
    index_loaded: bool
    videos_indexed: int


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Check if the backend is running and indexes are loaded.
    
    Returns system status and index information for frontend monitoring.
    """
    index_loaded = (vector_index is not None and vector_index.is_loaded() and 
                   bm25_index is not None and bm25_index.is_loaded())
    videos_indexed = len(documents) if documents else 0
    
    return HealthResponse(
        status="ok",
        index_loaded=index_loaded,
        videos_indexed=videos_indexed
    )


@app.post("/ingest/batch", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_batch():
    """
    Process all videos in data/videos/ and build search indexes.
    
    This endpoint:
    1. Processes every video in data/videos/
    2. Extracts ASR, OCR, object detection, and metadata
    3. Builds combined documents
    4. Creates FAISS vector index and BM25 index
    5. Saves indexes to disk for fast startup
    
    Returns summary of processing results.
    """
    global documents, vector_index, bm25_index
    
    start_time = time.time()
    logger.info("Starting batch ingestion...")
    
    # Find all video files
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    video_files = [
        f for f in VIDEOS_DIR.iterdir() 
        if f.is_file() and f.suffix.lower() in video_extensions
    ]
    
    if not video_files:
        logger.warning("No video files found in data/videos/")
        return IngestResponse(
            videos_processed=0,
            videos_failed=[],
            time_taken_seconds=0.0
        )
    
    logger.info(f"Found {len(video_files)} video files to process")
    
    # Initialize combiner
    combiner = DocumentCombiner()
    extractor = VideoExtractor()
    
    # Process videos
    processed_docs = {}
    failed_videos = []
    
    for video_file in video_files:
        video_id = video_file.stem
        video_path = str(video_file)
        
        try:
            logger.info(f"Processing {video_id}...")
            
            # Generate thumbnail
            thumbnail_path = str(THUMBNAILS_DIR / f"{video_id}.jpg")
            extractor.generate_thumbnail(video_path, thumbnail_path)
            
            # Create combined document
            document = combiner.create_combined_document(
                video_path,
                video_id,
                original_caption=None,  # Add caption support if using MSR-VTT
                num_frames=5
            )
            
            # Add thumbnail path to document
            document["thumbnail_path"] = thumbnail_path
            document["video_path"] = video_path
            
            processed_docs[video_id] = document
            logger.info(f"Successfully processed {video_id}")
            
        except Exception as e:
            logger.error(f"Failed to process {video_id}: {e}")
            failed_videos.append(video_id)
    
    # Build indexes
    if processed_docs:
        logger.info("Building search indexes...")
        
        # Build vector index
        vector_index = get_vector_index()
        vector_index.build_index(processed_docs)
        
        # Build BM25 index
        bm25_index = get_bm25_index()
        bm25_index.build_index(processed_docs)
        
        # Save indexes to disk
        vector_index.save(str(INDEX_STORE_DIR))
        bm25_index.save(str(INDEX_STORE_DIR))
        
        # Save documents metadata
        import pickle
        with open(INDEX_STORE_DIR / "documents.pkl", "wb") as f:
            pickle.dump(processed_docs, f)
        
        # Update global documents
        documents = processed_docs
        
        logger.info(f"Indexes built and saved for {len(processed_docs)} videos")
    
    time_taken = time.time() - start_time
    
    return IngestResponse(
        videos_processed=len(processed_docs),
        videos_failed=failed_videos,
        time_taken_seconds=round(time_taken, 2)
    )


@app.get("/search", response_model=SearchResponse, tags=["Search"])
async def search(
    q: str = Query(..., description="Search query", min_length=1),
    top_k: int = Query(10, description="Number of results to return", ge=1, le=50)
):
    """
    Search for videos using the hybrid ranking pipeline.
    
    This endpoint:
    1. Performs vector retrieval (FAISS) to get top 20 candidates
    2. Re-ranks using hybrid scoring (vector + BM25 + keyword bonus)
    3. Returns top_k results with detailed scores and explanations
    
    Returns ranked video results with relevance scores and explanations.
    """
    global vector_index, bm25_index, documents
    
    if vector_index is None or bm25_index is None or not documents:
        raise HTTPException(
            status_code=503,
            detail="Search index not loaded. Run /ingest/batch first."
        )
    
    start_time = time.time()
    logger.info(f"Search query: '{q}', top_k: {top_k}")
    
    # Stage 1: Vector retrieval (get top 20 candidates)
    vector_results = vector_index.search(q, k=20)
    
    # Build candidate list
    candidates = []
    for result in vector_results:
        video_id = result["video_id"]
        if video_id in documents:
            candidates.append(documents[video_id])
    
    if not candidates:
        logger.warning("No candidates found in vector search")
        return SearchResponse(query=q, results=[], took_ms=0)
    
    # Get BM25 scores for all candidates
    bm25_scores = bm25_index.get_scores(q)
    
    # Get vector scores for all candidates
    vector_scores = {r["video_id"]: r["score"] for r in vector_results}
    
    # Stage 2: Hybrid re-ranking
    ranked_results = rank(q, candidates, vector_scores, bm25_scores)
    
    # Format results for API response
    api_results = []
    for i, result in enumerate(ranked_results[:top_k]):
        # Generate explanation
        explanation = explain_match(q, {
            "transcript": result.transcript,
            "ocr_text": result.ocr_text,
            "objects": result.objects
        })
        
        api_results.append({
            "video_id": result.video_id,
            "final_score": round(result.final_score, 3),
            "vector_score": round(result.vector_score, 3),
            "bm25_score": round(result.bm25_score, 3),
            "why_matched": explanation,
            "thumbnail_url": f"/thumbnail/{result.video_id}",
            "video_url": f"/video/{result.video_id}",
            "duration_seconds": round(result.duration, 2)
        })
    
    took_ms = int((time.time() - start_time) * 1000)
    logger.info(f"Search completed in {took_ms}ms, returned {len(api_results)} results")
    
    return SearchResponse(query=q, results=api_results, took_ms=took_ms)


@app.get("/video/{video_id}", tags=["Media"])
async def get_video(video_id: str):
    """
    Stream a video file with HTTP range request support.
    
    Supports seeking in HTML5 video players by handling byte range requests.
    This is critical for proper frontend video playback.
    """
    # Find video file
    video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    video_path = None
    
    for ext in video_extensions:
        potential_path = VIDEOS_DIR / f"{video_id}{ext}"
        if potential_path.exists():
            video_path = potential_path
            break
    
    if not video_path or not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    
    # Return file with range support (FileResponse handles this automatically)
    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=f"{video_id}{video_path.suffix}"
    )


@app.get("/thumbnail/{video_id}", tags=["Media"])
async def get_thumbnail(video_id: str):
    """
    Serve a JPEG thumbnail for a video.
    
    Thumbnails are generated during ingestion and saved to data/thumbnails/.
    """
    thumbnail_path = THUMBNAILS_DIR / f"{video_id}.jpg"
    
    if not thumbnail_path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    
    return FileResponse(
        thumbnail_path,
        media_type="image/jpeg",
        filename=f"{video_id}.jpg"
    )


if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Enable auto-reload during development
        log_level="info"
    )
