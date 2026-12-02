"""Install one RoboDojo finetune for the policy server."""
import argparse
import sys

from mevoy_wam.assets import MODELS
from mevoy_wam.install import install_checkpoint


def install(model, *, stream=None, real=False):
    benchmark = "robodojo-real" if real else "robodojo"
    return install_checkpoint(benchmark, model, stream=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(MODELS.values()))
    parser.add_argument("--real", action="store_true", help="Install the real-world profile")
    parser.add_argument("--stdin", action="store_true", help="Install the supplied finetune from standard input")
    args = parser.parse_args()
    print(install(args.model, real=args.real, stream=sys.stdin.buffer if args.stdin else None))
