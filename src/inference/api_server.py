"""
FastAPI server for Llama-Tool-Specialist with OpenAI-compatible API.
"""

import time
import uuid
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from .model_loader import ModelLoader
from .function_parser import FunctionCallParser
from ..data.formatters import Llama31ChatFormatter


# Pydantic models for OpenAI-compatible API

class FunctionDefinition(BaseModel):
    """Function definition in OpenAI format."""
    name: str
    description: Optional[str] = None
    parameters: Dict[str, Any]


class Message(BaseModel):
    """Chat message."""
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """Chat completion request."""
    model: str = "llama-tool-specialist"
    messages: List[Message]
    functions: Optional[List[FunctionDefinition]] = None
    function_call: Optional[str] = "auto"  # "auto", "none", or {"name": "function_name"}
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


class FunctionCall(BaseModel):
    """Function call response."""
    name: str
    arguments: str  # JSON string


class ChatMessage(BaseModel):
    """Response message."""
    role: str = "assistant"
    content: Optional[str] = None
    function_call: Optional[FunctionCall] = None


class ChatCompletionChoice(BaseModel):
    """Chat completion choice."""
    index: int
    message: ChatMessage
    finish_reason: str


class Usage(BaseModel):
    """Token usage statistics."""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    """Chat completion response."""
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Usage


# FastAPI app

app = FastAPI(
    title="Llama-Tool-Specialist API",
    description="OpenAI-compatible function calling API powered by fine-tuned Llama 3.1",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model loader
model_loader: Optional[ModelLoader] = None
formatter = Llama31ChatFormatter()
parser = FunctionCallParser()


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global model_loader
    import os

    model_path = os.getenv("MODEL_PATH", "models/llama-tool-specialist-v1/merged_model")

    print(f"Loading model from: {model_path}")

    model_loader = ModelLoader(
        model_path=model_path,
        max_seq_length=2048,
        load_in_4bit=True
    )

    model_loader.load()

    print("✓ API server ready")


@app.on_event("shutdown")
async def shutdown_event():
    """Unload model on shutdown."""
    global model_loader
    if model_loader:
        model_loader.unload()


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Llama-Tool-Specialist API",
        "version": "1.0.0",
        "description": "OpenAI-compatible function calling API"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model_loader is not None and model_loader.model is not None
    }


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(request: ChatCompletionRequest):
    """
    Create a chat completion with optional function calling.
    OpenAI-compatible endpoint.
    """
    if model_loader is None or model_loader.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Extract user message (last message)
    if not request.messages:
        raise HTTPException(status_code=400, detail="No messages provided")

    user_message = request.messages[-1].content

    # Convert functions to list of dicts
    functions = [func.dict() for func in request.functions] if request.functions else []

    # Format prompt using Llama 3.1 chat template
    prompt = formatter.create_chat_message(
        user_message=user_message,
        functions=functions,
        assistant_response="",
        function_call=None
    )

    # Generate response
    start_time = time.time()

    try:
        generated_text = model_loader.generate(
            prompt=prompt,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=request.temperature > 0.0
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    latency = time.time() - start_time

    # Parse function call from generated text
    function_call = None
    content = generated_text

    if functions and request.function_call != "none":
        parsed_call = parser.parse_function_call(generated_text)

        if parsed_call:
            function_call = FunctionCall(
                name=parsed_call['name'],
                arguments=str(parsed_call['arguments'])
            )
            content = None  # No content when function call is made

    # Create response
    message = ChatMessage(
        role="assistant",
        content=content,
        function_call=function_call
    )

    choice = ChatCompletionChoice(
        index=0,
        message=message,
        finish_reason="function_call" if function_call else "stop"
    )

    # Estimate token usage (simplified)
    prompt_tokens = len(prompt.split())
    completion_tokens = len(generated_text.split())

    usage = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens
    )

    response = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
        created=int(time.time()),
        model=request.model,
        choices=[choice],
        usage=usage
    )

    # Log request (optional)
    print(f"Request processed in {latency:.3f}s | Tokens: {usage.total_tokens}")

    return response


@app.get("/v1/models")
async def list_models():
    """List available models."""
    return {
        "object": "list",
        "data": [
            {
                "id": "llama-tool-specialist",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "custom"
            }
        ]
    }


def start_server(
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False
):
    """
    Start the API server.

    Args:
        model_path: Path to model directory
        host: Host to bind to
        port: Port to bind to
        reload: Enable auto-reload (dev mode)
    """
    import os
    os.environ["MODEL_PATH"] = model_path

    uvicorn.run(
        "src.inference.api_server:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Start Llama-Tool-Specialist API server")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host")
    parser.add_argument("--port", type=int, default=8000, help="Port")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    args = parser.parse_args()

    start_server(
        model_path=args.model_path,
        host=args.host,
        port=args.port,
        reload=args.reload
    )
