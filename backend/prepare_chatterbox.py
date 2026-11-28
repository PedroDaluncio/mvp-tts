"""Install the pinned Chatterbox pt-BR model once for local, offline inference."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download


DESTINATION = Path(__file__).resolve().parent / "models" / "chatterbox-pt-br"


def main():
    if DESTINATION.is_dir():
        print(f"Using existing model at {DESTINATION}")
        return

    DESTINATION.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=DESTINATION.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        code = snapshot_download(
            "ResembleAI/Chatterbox-Multilingual-TTS-pt-br", repo_type="space",
            revision="9e515821e826e207cd617a0fdd0223899ed108ea",
            allow_patterns=["chatterbox/src/**/*.py"],
        )
        shutil.copytree(Path(code) / "chatterbox/src", bundle / "src",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        assets = [
            ("ResembleAI/Chatterbox-Multilingual-pt-br", "b3952f18bc2eaa72b9bd7c17d2c4653bcad4770d",
             ["t3_pt_br.safetensors", "s3gen_v3.pt", "grapheme_mtl_merged_expanded_v1.json"]),
            ("ResembleAI/chatterbox", "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18", ["ve.pt", "conds.pt"]),
        ]
        for repo, revision, filenames in assets:
            for filename in filenames:
                source = hf_hub_download(repo, filename, revision=revision)
                shutil.copyfile(source, bundle / filename)
        bundle.rename(DESTINATION)
    print(f"Installed model at {DESTINATION}")


if __name__ == "__main__":
    main()
