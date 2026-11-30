"""Build a fresh Forge app against a tagged Augur release."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="Git URL of the Augur package")
    parser.add_argument("tag", help="Release tag, for example v0.1.0")
    parser.add_argument("model_dir", type=Path, help="Downloaded all-MiniLM-L6-v2 checkpoint")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve(strict=True)
    for asset in ("tokenizer.json", "model.safetensors"):
        if not (model_dir / asset).is_file():
            parser.error(f"{model_dir / asset} is missing")

    example = Path(__file__).resolve().parent.parent / "examples" / "embed.march"
    with tempfile.TemporaryDirectory(prefix="augur-consumer-") as directory:
        project = Path(directory) / "online"
        (project / "lib").mkdir(parents=True)
        (project / "forge.toml").write_text(
            f"""[package]
name = "package_consumer"
type = "app"

[deps]
augur = {{ git = {json.dumps(args.repository)}, tag = {json.dumps(args.tag)}, grant = ["IO.FileRead", "IO.Foreign"] }}

[ffi]
dependencies = ["augur", "blas"]
""",
            encoding="utf-8",
        )
        shutil.copyfile(example, project / "lib" / "package_consumer.march")

        subprocess.run(["forge", "deps"], cwd=project, check=True)
        with (project / "forge.lock").open("rb") as file:
            packages = {entry["name"]: entry for entry in tomllib.load(file)["package"]}
        for name in ("augur", "tensor-cpu", "blas"):
            entry = packages.get(name, {})
            if not (entry.get("commit") or entry.get("checksum")):
                raise RuntimeError(f"forge.lock did not pin {name} to a commit or checksum")

        subprocess.run(["forge", "build", "--locked"], cwd=project, check=True)
        offline = Path(directory) / "offline"
        offline.mkdir()
        for filename in ("forge.toml", "forge.lock"):
            shutil.copyfile(project / filename, offline / filename)
        shutil.copytree(project / "lib", offline / "lib")
        subprocess.run(["forge", "--offline", "build", "--locked"], cwd=offline, check=True)
        output = subprocess.check_output(
            [
                str(offline / ".march/build/debug/package_consumer"),
                str(model_dir),
                "A clean package boundary.",
            ],
            cwd=offline,
            text=True,
        )
        result = json.loads(output)
        if result["token_ids"] != [101, 1037, 4550, 7427, 6192, 1012, 102]:
            raise RuntimeError(f"Unexpected tokenizer output {result['token_ids']}")
        embedding = result["embedding"]
        if len(embedding) != 384 or not all(math.isfinite(value) for value in embedding):
            raise RuntimeError("Expected 384 finite embedding values")
        norm = math.sqrt(sum(value * value for value in embedding))
        if not math.isclose(norm, 1.0, rel_tol=1e-5):
            raise RuntimeError(f"Expected a normalized embedding, got norm {norm}")
        print(f"Verified 384 embedding values from {args.tag} in a locked standalone consumer")


if __name__ == "__main__":
    main()
