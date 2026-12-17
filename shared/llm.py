"""Model settings and a small chat helper used by every system."""
import json
import os
from pathlib import Path

from openai import OpenAI
from openai.resources.chat.completions import Completions

ROOT = Path(__file__).resolve().parent.parent
OLLAMA_URL = "http://localhost:11434/v1"


def load_env() -> None:
    """Read ../.env without overriding variables that are already set."""
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#") and value.strip():
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_env()

# Any OpenAI-compatible endpoint works. lazygraphrag/settings.yaml reads the same
# variables, so the defaults have to be in the environment.
for name, default in {"EMBEDDING_BASE_URL": OLLAMA_URL, "EMBEDDING_MODEL": "bge-m3",
                      "EMBEDDING_API_KEY": "ollama", "EMBEDDING_DIM": "1024",
                      "EMBEDDING_BATCH": "8"}.items():
    os.environ.setdefault(name, default)
EMBEDDING_URL = os.environ["EMBEDDING_BASE_URL"]
EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]
EMBEDDING_BATCH = int(os.environ["EMBEDDING_BATCH"])

PROVIDER = os.getenv("LLM_PROVIDER", "local")

if PROVIDER == "local":
    MODEL = os.getenv("LLM_MODEL", "gemma4:e2b")
    BASE_URL, API_KEY_ENV = OLLAMA_URL, None
    # Gemma thinks before answering by default, which is very slow on a CPU.
    EXTRA = {"temperature": 0, "reasoning_effort": "none"}
    WORKERS = 1
elif PROVIDER == "anthropic":
    MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
    BASE_URL, API_KEY_ENV = "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"
    EXTRA = {"extra_body": {"thinking": {"type": "disabled"}}}   # rejects temperature
    WORKERS = 4
else:
    raise SystemExit(f"LLM_PROVIDER must be 'local' or 'anthropic', not {PROVIDER!r}")

if API_KEY_ENV and not os.getenv(API_KEY_ENV):
    raise SystemExit(f"{API_KEY_ENV} is empty. Add it to {ROOT / '.env'}")

chat_client = OpenAI(
    base_url=BASE_URL, api_key=os.environ[API_KEY_ENV] if API_KEY_ENV else "ollama", timeout=900)
embed_client = OpenAI(
    base_url=EMBEDDING_URL, api_key=os.environ["EMBEDDING_API_KEY"], timeout=900)


def log_usage(path: str) -> None:
    """Append the tokens used by every chat call in this process to a file, one
    JSON object per line. Patches the client class so HippoRAG's calls count too."""
    create = Completions.create

    def logged(*args, **kwargs):
        reply = create(*args, **kwargs)
        with open(path, "a") as file:
            file.write(json.dumps({"in": reply.usage.prompt_tokens, "out": reply.usage.completion_tokens}) + "\n")
        return reply
    Completions.create = logged


if os.getenv("USAGE_LOG"):  # set by eval/run.py
    log_usage(os.environ["USAGE_LOG"])


def chat(prompt: str, max_tokens: int = 700) -> str:
    reply = chat_client.chat.completions.create(
        model=MODEL, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}], **EXTRA)
    return (reply.choices[0].message.content or "").strip()


def embed(text: str) -> list[float]:
    return embed_client.embeddings.create(
        model=EMBEDDING_MODEL, input=[text], encoding_format="float").data[0].embedding


ANSWER_TOKENS = 1500  # longest final answer, the same for every system


def answer(question: str, context: str) -> str:
    return chat(
        "Answer the question using only the context below. Cite the source file names in "
        "brackets. If the context does not contain the answer, say so.\n\n"
        f"# Context\n{context}\n\n# Question\n{question}", ANSWER_TOKENS)
