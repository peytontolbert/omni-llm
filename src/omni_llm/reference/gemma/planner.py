"""Local Gemma 4 text planner using the project's GGUF inference engine."""

import json
import os
from threading import Lock
import torch
from tokenizers import Tokenizer
from fastapi import FastAPI
from pydantic import BaseModel, Field

from omni_llm.config import MODELS, PLANNER_PORT
from .gemma import Gemma4
from .generation import generate


class Query(BaseModel):
    content: str = Field(max_length=32000)


app = FastAPI(docs_url=None, redoc_url=None)
guard = Lock()
engine = None
tok = None


def load():
    global engine, tok
    if engine is None:
        torch.set_num_threads(3)
        tok = Tokenizer.from_file(os.getenv("OMNI_TOKENIZER", str(MODELS / "google/gemma-4-12B-it/tokenizer.json")))
        engine = Gemma4(
            os.getenv("OMNI_GGUF", str(MODELS / "google/gemma-4-12B-it-qat-q4_0-gguf/gemma-4-12b-it-qat-q4_0.gguf")),
            os.getenv("OMNI_PLANNER_DEVICES", "cuda:0" if torch.cuda.is_available() else "cpu").split(","),
        )
        print("Gemma 4 ready", flush=True)


@app.post("/plan")
def plan(q: Query):
    with guard, torch.inference_mode():
        load()
        for _, reply in generate(
            [q.content],
            engine,
            tok,
            instruction="Respond with precisely one JSON object.\n",
            prefix="{",
            end="<turn|>",
            max_tokens=520,
        ):
            obj, _ = json.JSONDecoder().raw_decode(reply.strip())
            return obj


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PLANNER_PORT)
