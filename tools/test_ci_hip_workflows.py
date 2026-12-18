"""The HIP, image, and release workflows name the targets they must keep."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
TOKEN = re.compile(r"hf_[A-Za-z0-9]{8,}")


class HipWorkflowTests(unittest.TestCase):
    def test_hip_matrix_and_optional_gpu_job(self):
        text = (WORKFLOWS / "build-hip.yml").read_text(encoding="utf-8")
        self.assertIn("ubuntu-latest", text)
        self.assertIn("windows-latest", text)
        self.assertIn("gfx1151", text)
        self.assertIn("rocm/dev-ubuntu-24.04:7.2.4", text)
        self.assertIn("-install", text)
        self.assertIn('HIP_SDK_VERSION: "7.2"', text)
        self.assertIn("hip-sdk-${{ env.HIP_SDK_VERSION }}", text)
        self.assertIn("b13095", text)
        self.assertIn("vars.HAS_GFX1151_RUNNER == 'true'", text)
        self.assertIn("self-hosted", text)
        self.assertIn("ccache", text)
        self.assertIn("sccache", text)
        self.assertIn("cache: pip", text)

    def test_images_and_release_targets(self):
        docker = (WORKFLOWS / "docker.yml").read_text(encoding="utf-8")
        release = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
        fleet = (WORKFLOWS / "fleet-index.yml").read_text(encoding="utf-8")
        self.assertIn("ghcr.io/staccdotsol/${{ matrix.name }}", docker)
        self.assertIn("name: tensorfold-rocm", docker)
        self.assertIn("name: llama-cpp-hip", docker)
        self.assertIn("type=gha", docker)
        self.assertIn("github.token", docker)
        self.assertIn("v0.1.", release)
        self.assertIn("secrets.HF_TOKEN", release)
        self.assertIn("publish/manifest.yaml", release)
        self.assertIn("--strict", fleet)
        self.assertIn("--fail-on-new-gaps", fleet)
        self.assertIn("continue-on-error: true", fleet)
        self.assertIn("17 7 * * *", fleet)

    def test_no_token_literals_in_ci_files(self):
        paths = list(WORKFLOWS.glob("*.yml"))
        paths.extend([
            ROOT / "publish" / "manifest.yaml",
            ROOT / "tools" / "hf_publish.py",
            ROOT / "tools" / "fleet_index_check.py",
            ROOT / "docs" / "ci.md",
        ])
        for path in paths:
            self.assertIsNone(TOKEN.search(path.read_text(encoding="utf-8")), path.name)


if __name__ == "__main__":
    unittest.main()
