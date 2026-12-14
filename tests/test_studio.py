"""Exercise the installed package with lightweight replacement models."""

import json
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from omni_llm import Artifact, ChatCompletionsPlanner, OmniLLM, Specialist
from omni_llm.specialists import TOOLS


def draw(prompt, inputs, out, seed):
    from PIL import Image

    path = out / "test.png"
    Image.new("RGB", (4, 3), "red").save(path)
    return [Artifact(path, "Test image", "image")]


class RuntimeTest(unittest.TestCase):
    def test_library_and_studio_use_replacements(self):
        def choose(messages):
            self.assertEqual(messages[-1]["content"], "draw something")
            return {
                "mode": "image",
                "prompt": "a red rectangle",
                "reply": "",
                "use_image": False,
            }

        runtime = OmniLLM(
            planner=choose,
            planner_name="Test planner",
            specialists={"image": Specialist("Test renderer", draw)},
        )
        from omni_llm.studio import app

        with (
            TemporaryDirectory() as tmp,
            patch.object(app, "DATA", Path(tmp)),
            patch.object(app, "runtime", runtime),
        ):
            session = app.new_session()
            d = Path(tmp) / session["id"]
            with patch.object(app.queue, "submit") as queued:
                app.submit(session["id"], app.Turn(text="draw something"))
                fn, *args = queued.call_args.args
                fn(*args)
            turn = app.read(d)["turns"][-1]
            self.assertEqual(session["model"], "Test planner")
            self.assertEqual(turn["status"], "done", turn["reply"])
            self.assertIn("Test renderer", turn["reply"])
            self.assertEqual(
                (d / turn["assets"][0]["path"]).read_bytes()[:8], b"\x89PNG\r\n\x1a\n"
            )

    def test_direct_tool_skips_planner_and_confines_artifacts(self):
        runtime = OmniLLM(
            planner=lambda _: self.fail("unexpected planner call"),
            specialists={
                "image": Specialist(
                    "Bad renderer",
                    lambda p, i, out, s: [
                        Artifact(out.parent / "private", "test", "file")
                    ],
                )
            },
        )
        self.assertEqual(
            runtime.plan("a wooden violin", "image").prompt, "a wooden violin"
        )
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "private").write_text("test")
            with self.assertRaisesRegex(ValueError, "Invalid image artifact"):
                runtime.generate("image", "test", output_dir=Path(tmp) / "out")

    def test_reference_catalog(self):
        catalog = json.loads(
            files("omni_llm").joinpath("catalog/models.json").read_text()
        )
        expected = set(TOOLS) | {"planner", "image", "video", "far", "mesh", "mask"}
        self.assertEqual(set(catalog["tools"]), expected)
        for keys in catalog["tools"].values():
            for key in keys:
                group = catalog["groups"][key]
                self.assertRegex(group["revision"], r"^[0-9a-f]{40}$")
                for entry in group["files"]:
                    path = Path(entry["path"])
                    self.assertFalse(path.is_absolute())
                    self.assertNotIn("..", path.parts)
                    self.assertGreater(entry["bytes"], 0)
                    self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")

    def test_http_planner_contract(self):
        planner = ChatCompletionsPlanner("http://localhost:8000/v1/", "test-model")
        with patch("omni_llm.runtime.requests.post") as post:
            post.return_value.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"mode": "chat", "reply": "hello", "use_image": False}
                            )
                        }
                    }
                ]
            }
            plan = OmniLLM(planner=planner).plan("hi")
            self.assertEqual(plan.reply, "hello")
            self.assertEqual(
                post.call_args.args[0], "http://localhost:8000/v1/chat/completions"
            )
            self.assertEqual(post.call_args.kwargs["json"]["model"], "test-model")


if __name__ == "__main__":
    unittest.main()
