"""Verify the assistant target and nullable reasoning schema in a teacher export."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import export_hf_teacher
import pyarrow.parquet as pq


class TeacherExportTest(unittest.TestCase):
    def test_train_uses_teacher_and_validation_uses_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (root / "glm54-sft-train-per-prompt.csv").write_text(
                "id,accepted_for_sft,output_tokens,reasoning_tokens\ntrain,True,22,16\n"
            )
            (root / "glm54-sft-train-64k-per-prompt.csv").write_text(
                "id,accepted_for_sft,output_tokens,reasoning_tokens\n"
            )
            digests = {}
            for split in ("train", "validation"):
                user = {"role": "user", "content": split}
                reference = {
                    "id": split,
                    "source_id": split,
                    "prompt_sha256": hashlib.sha256(split.encode()).hexdigest(),
                    "messages": [user, {"role": "assistant", "content": "reference C"}],
                    "target_origin": "verified_reference_c",
                }
                path = data / f"{split}.jsonl"
                path.write_text(json.dumps(reference) + "\n")
                digests[f"data/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
                if split == "train":
                    teacher = root / "accepted.jsonl"
                    reference["messages"][1] = {
                        "role": "assistant",
                        "content": "teacher C",
                        "reasoning_content": "reason",
                    }
                    teacher.write_text(json.dumps(reference) + "\n")
            (root / "gcc-sft-v1.json").write_text(json.dumps({"files_sha256": digests}))
            final = {"combined_sft_sha256": hashlib.sha256(teacher.read_bytes()).hexdigest(), "attempts": []}
            (root / "glm54-sft-train-final.json").write_text(json.dumps(final))
            output = root / "output"
            with patch.object(export_hf_teacher, "ARTIFACTS", root):
                export_hf_teacher.export(root, teacher, output)
                teacher.write_text("{}\n")
                with self.assertRaisesRegex(ValueError, "differs from the recorded release"):
                    export_hf_teacher.export(root, teacher, root / "altered")
            train = pq.read_table(output / "data/train.parquet")
            validation = pq.read_table(output / "data/validation.parquet")
            self.assertEqual(train.schema, validation.schema)
            answer = train.to_pylist()[0]["messages"][1]
            self.assertEqual((answer["content"], answer["reasoning_content"]), ("teacher C", "reason"))
            target = validation.to_pylist()[0]
            self.assertEqual(target["messages"][1]["content"], "reference C")
            self.assertIsNone(target["messages"][1]["reasoning_content"])
            self.assertIsNone(target["output_tokens"])
            self.assertFalse((root / "altered").exists())
