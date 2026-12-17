import hashlib
import json
import os
import zipfile
from pathlib import Path

from benchmarks.run_track21 import Corpus, Qrels

DIGEST = "f061d10879aa2ef645db680bfc699fe6e756e922e48dc6c6a98c4979e091c1c8"


def qampari() -> Corpus:
    path = Path(os.environ["RUN_TMP"]) / "qampari.zip"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected QAMPARI archive")
    docs: dict[str, str] = {}
    queries: dict[str, str] = {}
    test: Qrels = {}
    with (
        zipfile.ZipFile(path) as archive,
        archive.open("qampari_data/test_data.jsonl") as stream,
    ):
        for line in stream:
            item = json.loads(line)
            q = str(item["qid"])
            queries[q] = item["question_text"]
            test[q] = {}
            for answer in item["answer_list"]:
                for proof in answer["proof"]:
                    text = " ".join(proof["proof_text"].split())
                    key = hashlib.sha256(text.encode()).hexdigest()
                    docs[key] = text
                    test[q][key] = 1
    if len(test) != 1000 or not all(test.values()):
        raise ValueError("Incomplete QAMPARI test evidence")
    return Corpus(dict(sorted(docs.items())), queries, {}, test, 0)
