"""Install one benchmark finetune and its shared inference components."""
import argparse
import hashlib
import json
import os
import shutil
from contextlib import nullcontext
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile

from huggingface_hub import hf_hub_download

from .assets import DigestMismatch, MODELS, PUBLIC, _open_directory, _read, _store, public_bundle

BENCHMARKS = ("robotwin", "robodojo", "robodojo-real")
LICENSES = {
    "wan": ("LICENSE.txt", 11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    "dino": ("LICENSE.md", 7503, "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e"),
}


def _weight_info(benchmark, model):
    if benchmark not in BENCHMARKS or model not in MODELS.values():
        raise ValueError("Unknown benchmark or model")
    package = "mevoy_wam.profiles" if benchmark == "robotwin" else "mevoy_wam.robodojo_profiles"
    name = {"MevoY-WAM-Mutual-0": "mutual-0.json", "MevoY-WAM-Mux-0": "mux-0.json"}[model]
    if benchmark == "robodojo-real":
        name = "real-" + name
    return json.loads(files(package).joinpath(name).read_text())["weights"]


def _source(weight, filename, from_dir):
    if from_dir is not None:
        return Path(from_dir) / filename
    return Path(hf_hub_download(repo_id=weight["repository"], revision=weight["revision"],
                                filename=filename, endpoint="https://huggingface.co"))


def _install_file(directory, filename, size, digest, open_source):
    with _open_directory(directory) as parent:
        try:
            _read(directory, filename, digest)
            return directory / filename
        except (FileNotFoundError, DigestMismatch):
            pass
        with NamedTemporaryFile(dir=f"/proc/self/fd/{parent}", prefix=".download-", delete=False) as stage:
            try:
                h = hashlib.sha256()
                with open_source() as source:
                    while block := source.read(8 << 20):
                        if stage.tell() + len(block) > size:
                            raise ValueError(f"{filename} exceeds the expected size")
                        stage.write(block)
                        h.update(block)
                if stage.tell() != size or h.hexdigest() != digest:
                    raise DigestMismatch(f"{filename} does not match the release manifest")
                stage.flush()
                os.fsync(stage.fileno())
                os.replace(Path(stage.name).name, filename, src_dir_fd=parent, dst_dir_fd=parent)
                os.fsync(parent)
            finally:
                Path(stage.name).unlink(missing_ok=True)
    return directory / filename


def install_checkpoint(benchmark, model, *, stream=None, from_dir=None):
    weight = _weight_info(benchmark, model)
    directory = _store()
    for component in (benchmark, model):
        with _open_directory(directory) as parent:
            try:
                os.mkdir(component, mode=0o700, dir_fd=parent)
            except FileExistsError:
                pass
        directory = directory / component

    def open_checkpoint():
        if stream is not None:
            return nullcontext(stream)
        return _source(weight, weight["path"], from_dir).open("rb")

    return _install_file(directory, "model.safetensors", weight["bytes"], weight["sha256"], open_checkpoint)


def _install_shared(kind, weight, from_dir):
    def source(name):
        return _source(weight, f"shared/{kind}/{name}", from_dir)

    def populate(stage, pins):
        for name in pins:
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(source(name), destination)

    directory = public_bundle(kind, populate=populate)
    # Also verify large files when reusing a bundle installed by an earlier release.
    for name, digest in PUBLIC[kind][2].items():
        _read(directory, name, digest)
    filename, size, digest = LICENSES[kind]
    _install_file(directory, filename, size, digest, lambda: source(filename).open("rb"))


def install(benchmark, model, *, from_dir=None):
    weight = _weight_info(benchmark, model)
    path = install_checkpoint(benchmark, model, from_dir=from_dir)
    _install_shared("wan", weight, from_dir)
    if model == MODELS["Mux"]:
        _install_shared("dino", weight, from_dir)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--model", required=True, choices=list(MODELS.values()))
    parser.add_argument("--from-dir", type=Path, help="Read from a local copy of the model repository")
    args = parser.parse_args()
    print(install(args.benchmark, args.model, from_dir=args.from_dir))
