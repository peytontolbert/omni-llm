import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

from omni_llm import Artifact, OmniLLM
from omni_llm.config import checkpoint_path
from omni_llm.models import downloads, main
from omni_llm.profile import Profile, TEMPLATE, load_profile


def audio_fixture(prompt, paths, out, seed, *, model_id):
    artifact = out / "test.txt"
    artifact.write_text(model_id + " " + prompt)
    return [Artifact(artifact, "test", "file")]


class ModelConfigTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "models.toml"

    def load(self, text):
        self.path.write_text(text)
        return load_profile(self.path)

    def test_template_reuses_all_pins(self):
        profile = load_profile(TEMPLATE)
        for tool in profile.capabilities:
            self.assertEqual(downloads(profile, tool), downloads(Profile(), tool))

    def test_local_weights_keep_auxiliary_dependencies(self):
        p = self.load('[capabilities.speech]\ncheckpoint = "voice"')
        s = p.capabilities["speech"]
        self.assertEqual(s.checkpoint, self.root / "voice")
        groups, _ = downloads(p, "speech")
        self.assertEqual([g["repo"] for g in groups], ["charactr/vocos-mel-24khz"])
        import json

        with patch.dict(
            os.environ,
            OMNI_WORKER_CHECKPOINTS=json.dumps({s.original: str(s.directory)}),
        ):
            self.assertEqual(
                checkpoint_path("SWivid/F5-TTS/F5TTS_Base"), s.directory / "F5TTS_Base"
            )
            self.assertNotIn(
                s.directory, checkpoint_path("charactr/vocos-mel-24khz").parents
            )

    def test_replace_secondary_encoder(self):
        p = self.load(
            '[capabilities.speech.dependencies]\n"charactr/vocos-mel-24khz" = "./my-vocoder"'
        )
        groups, _ = downloads(p, "speech")
        self.assertEqual([g["repo"] for g in groups], ["SWivid/F5-TTS"])
        self.assertEqual(
            p.capabilities["speech"].dependencies["charactr/vocos-mel-24khz"],
            str(self.root / "my-vocoder"),
        )

    def test_alt_backend_fetch_and_inference_use_same_directory(self):
        p = self.load(
            '[capabilities.image]\nbackend="z-image"\nmodel="org/my-model"\nrevision="v2"'
        )
        spec = p.capabilities["image"]
        from types import SimpleNamespace
        from unittest.mock import Mock

        hub = SimpleNamespace(snapshot_download=Mock())
        with (
            patch.dict(sys.modules, huggingface_hub=hub),
            patch.object(
                sys,
                "argv",
                ["omni-models", "--config", str(self.path), "fetch", "image"],
            ),
        ):
            main()
        hub.snapshot_download.assert_called_once_with(
            "org/my-model", revision="v2", local_dir=spec.directory
        )

        def worker(command, **args):
            import json

            req = json.loads(args["input"])
            self.assertEqual(req["mode"], "z-image")
            self.assertEqual(
                json.loads(args["env"]["OMNI_WORKER_CHECKPOINTS"]),
                {spec.original: str(spec.directory)},
            )
            out = Path(req["out"])
            (out / "image.png").write_bytes(b"fixture")
            (out / "outputs.json").write_text('[["image.png","fixture","image"]]')
            return SimpleNamespace(returncode=0)

        with patch("omni_llm.runtime.subprocess.run", side_effect=worker):
            artifacts = p.runtime().generate(
                "image", "test", output_dir=self.root / "out"
            )
            self.assertEqual(artifacts[0].path.read_bytes(), b"fixture")

    def test_custom_tool_and_endpoint_from_env(self):
        self.load(f'''[planner]
provider = "chat-completions"
model = "other-llm"
base_url = "http://localhost:8000/v1"
[capabilities.foley]
adapter = "{__name__}:audio_fixture"
[capabilities.foley.options]
model_id = "custom-model"
''')
        with patch.dict(os.environ, OMNI_CONFIG=str(self.path)):
            runtime = OmniLLM.from_config()
        self.assertEqual(runtime.planner_name, "other-llm")
        self.assertIn("foley", runtime.modes)
        artifacts = runtime.generate("foley", "rain", output_dir=self.root / "out")
        self.assertEqual(artifacts[0].path.read_text(), "custom-model rain")
        from omni_llm.studio import app

        with patch.object(app, "runtime", runtime):
            self.assertIn("foley", app.catalog())
            self.assertEqual(app.Turn(text="rain", mode="foley").mode, "foley")

    def test_invalid_settings_fail_at_load(self):
        for settings in [
            'backend="missing"',
            'model="org/model"\ncheckpoint="here"',
            "requird=[]",
        ]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.load("[capabilities.image]\n" + settings)
