"""
Part 10: put Qwen3-0.6B-on-my-own-code online as a Hugging Face Space (free CPU, Gradio).

What goes up: steps/15_deploy/space/ (app.py, requirements.txt, README.md with the Space settings)
plus llm/qwen3.py, the same file step 12 uses. The Space downloads the weights from the Hub itself
(preload_from_hub), so nothing big is uploaded from this laptop and no Docker runs here.

One-time login first (you paste your own token, with 'write' access, from huggingface.co/settings/tokens):
      hf auth login
Run:  python steps/15_deploy/push_space.py              (--name qwen3-own-code)
Log:  logs/deploy_space.txt
"""
import argparse
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.runlog import RunLog

SPACE_DIR = Path(__file__).resolve().parent / "space"


def main(args):
    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    print(f"space: {repo_id}")

    ops = [CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p))
           for p in sorted(SPACE_DIR.iterdir()) if p.is_file()]
    ops += [CommitOperationAdd(path_in_repo="llm/qwen3.py", path_or_fileobj=str(ROOT / "llm" / "qwen3.py")),
            CommitOperationAdd(path_in_repo="llm/__init__.py", path_or_fileobj=b"")]
    for op in ops:
        print(f"  upload {op.path_in_repo}")
    info = api.create_commit(repo_id, repo_type="space", operations=ops,
                             commit_message="Deploy Qwen3-0.6B on my own Llama-style code")
    print(f"commit: {info.oid[:7]}")

    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"\nbuilding... (installing torch and fetching 1.4 GB of weights on HF's side usually takes 3-8 min)")
    t0, last = time.time(), None
    while time.time() - t0 < args.wait * 60:
        stage = api.get_space_runtime(repo_id).stage
        if stage != last:
            print(f"  {(time.time() - t0) / 60:4.1f} min: {stage}", flush=True)
            last = stage
        if stage in ("RUNNING", "BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"):
            break
        time.sleep(15)
    print(f"\nstatus: {last}  |  {url}")
    if last != "RUNNING":
        print("not running yet: open the link and check the 'Logs' tab")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="qwen3-own-code")
    p.add_argument("--wait", type=int, default=20, help="minutes to wait for the build")
    a = p.parse_args()
    with RunLog("deploy_space"):
        main(a)
