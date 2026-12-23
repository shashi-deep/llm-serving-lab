"""Create embeddings.bin from questions.txt with a local embedding model (LM Studio).

Only needed if you change the questions. The file is committed, so nothing else needs a model.
"""

from __future__ import annotations

import json
import math
import struct
import urllib.request

import semcache

URL = "http://localhost:1234/v1/embeddings"
MODEL = "text-embedding-nomic-embed-text-v1.5"
PREFIX = "search_query: "  # the prefix this model's authors ask for on questions


def main() -> None:
    texts = [q.text for q in semcache.load_questions()]
    body = json.dumps({"model": MODEL, "input": [PREFIX + t for t in texts]}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        rows = [item["embedding"] for item in json.load(response)["data"]]
    out = bytearray(semcache.fingerprint(texts))
    for row in rows:
        length = math.sqrt(sum(x * x for x in row))
        out += struct.pack(f"<{semcache.SIZE}e", *(x / length for x in row))  # 16-bit floats
    (semcache.HERE / "embeddings.bin").write_bytes(out)
    print(f"{len(rows)} embeddings, {len(out):,} bytes")


if __name__ == "__main__":
    main()
