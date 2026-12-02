"""Resolve the finite set of assets used by the Linux benchmark policies."""
from contextlib import ExitStack, contextmanager
import errno
import hashlib
import os
from pathlib import Path
import pwd
import stat
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download


WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B"
WAN_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
DINO_REPO = "timm/vit_base_patch16_dinov3.lvd1689m"
DINO_REVISION = "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da"
DINO_HASH = "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332"
TEXT = "models_t5_umt5-xxl-enc-bf16.pth"
VAE = "Wan2.2_VAE.pth"
WAN_FILES = {
    TEXT: "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d",
    VAE: "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36",
    "google/umt5-xxl/tokenizer_config.json": "ed9a3a8b0faa71a70a32847e0435fe036e6e112d4df4edb7bb48a921e344dc05",
    "google/umt5-xxl/special_tokens_map.json": "7b8a9f5040adb67b5805abdfd42c1f8d0f3d0e711f10726580eb3789cd0ad61d",
    "google/umt5-xxl/spiece.model": "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458",
    "google/umt5-xxl/tokenizer.json": "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b",
}


MODELS = {"Mutual": "MevoY-WAM-Mutual-0", "Mux": "MevoY-WAM-Mux-0"}
PUBLIC = {
    "wan": (WAN_REPO, WAN_REVISION, WAN_FILES),
    "dino": (DINO_REPO, DINO_REVISION, {"model.safetensors": DINO_HASH}),
}
ASSET_PATHS = {name: Path(name) for name in (*WAN_FILES, "model.safetensors", "LICENSE.txt", "LICENSE.md")}


class DigestMismatch(ValueError):
    """An installed file differs from its pinned digest."""


def _trusted(entry, *, directory):
    # Only the deployment account or root may change the directories and files.
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(entry.st_mode) or entry.st_uid not in (0, os.geteuid()) or entry.st_mode & 0o022:
        raise ValueError("Expected an owner-controlled asset directory or regular file")


def _store():
    home = Path(pwd.getpwuid(os.geteuid()).pw_dir)
    _trusted(home.lstat(), directory=True)
    root = home / ".mevoy-wam"
    root.mkdir(mode=0o700, exist_ok=True)
    _trusted(root.lstat(), directory=True)
    return root


@contextmanager
def _open_directory(directory):
    home = Path(pwd.getpwuid(os.geteuid()).pw_dir)
    parts = directory.relative_to(home / ".mevoy-wam").parts
    if ".." in parts:
        raise ValueError("Asset directory must be inside the deployment store")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as handles:
        parent = None
        # Every component after the account home is opened relative to its
        # verified parent. Renaming a directory cannot redirect the next open.
        for component in (home, ".mevoy-wam", *parts):
            try:
                parent = os.open(component, flags, dir_fd=parent)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError("Expected an asset directory without symlinks") from exc
                raise
            handles.callback(os.close, parent)
            _trusted(os.fstat(parent), directory=True)
        yield parent


def _read(directory, name, expected, reader=None):
    asset = ASSET_PATHS.get(name)
    if asset is None:
        raise ValueError("Invalid asset name")
    with _open_directory(directory / asset.parent) as parent:
        _trusted(os.stat(asset.name, dir_fd=parent, follow_symlinks=False), directory=False)
        fd = os.open(asset.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            _trusted(os.fstat(fd), directory=False)
            digest = hashlib.sha256()
            while block := os.read(fd, 8 << 20):
                digest.update(block)
            if digest.hexdigest() != expected:
                raise DigestMismatch(f"SHA-256 mismatch for {name}")
            if reader is not None:
                # Torch and safetensors mmap by filename. Reopen the verified inode.
                return reader(f"/proc/self/fd/{fd}")
        finally:
            os.close(fd)


def read_checkpoint(variant, config, digest, reader, *, benchmark="robotwin"):
    if benchmark not in ("robotwin", "robodojo", "robodojo-real"):
        raise ValueError("Unknown benchmark")
    model = MODELS[variant]
    store = _store()
    directory = store / benchmark / model
    allowed = (model, str(directory), str(directory / "model.safetensors"))
    for key in ("ckpt_name", "model_path", "checkpoint_path", "ckpt_path", "model_dir", "pretrained_path"):
        value = config.get(key)
        if value is not None and value != "" and str(value) not in allowed:
            raise ValueError(f"Select {model} or its installed checkpoint path")
    return _read(directory, "model.safetensors", digest, reader)


def _tokenizer_contents(directory):
    allowed = {Path(name).name for name in WAN_FILES if name.startswith("google/umt5-xxl/")}
    with _open_directory(directory / "google" / "umt5-xxl") as tokenizer:
        if set(os.listdir(tokenizer)) != allowed:
            raise ValueError("Unexpected files in the Wan tokenizer directory")


def public_bundle(kind, *, populate=None):
    repo, revision, pins = PUBLIC[kind]
    root = _store()
    directory = root / kind
    try:
        entry = directory.lstat()
    except FileNotFoundError:
        # A failed download never publishes a partial bundle. A concurrent
        # process may finish first; both use the same pinned revision.
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "files"
            stage.mkdir(mode=0o700)
            if populate is None:
                snapshot_download(repo_id=repo, revision=revision, allow_patterns=list(pins),
                                  local_dir=stage, cache_dir=tmp, token=False,
                                  endpoint="https://huggingface.co")
            else:
                populate(stage, pins)
            # The Hub client inherits the process umask. Seal its fresh,
            # private staging tree before exposing a bundle to the loader.
            for child in stage.rglob("*"):
                mode = child.lstat().st_mode
                if stat.S_ISDIR(mode):
                    child.chmod(0o700)
                elif stat.S_ISREG(mode):
                    child.chmod(0o600)
                else:
                    raise ValueError("Unexpected entry in downloaded bundle")
            for name, expected in pins.items():
                _read(stage, name, expected)
            if kind == "wan":
                _tokenizer_contents(stage)
            try:
                stage.rename(directory)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
        entry = directory.lstat()
    _trusted(entry, directory=True)
    if kind == "wan":
        _tokenizer_contents(directory)
        for name, digest in WAN_FILES.items():
            if name.startswith("google/umt5-xxl/"):
                _read(directory, name, digest)
    return directory


def read_wan(directory, name, reader):
    if directory != _store() / "wan":
        raise ValueError("Expected the installed Wan bundle")
    return _read(directory, name, WAN_FILES[name], reader)


def read_dino(reader):
    return _read(public_bundle("dino"), "model.safetensors", DINO_HASH, reader)
