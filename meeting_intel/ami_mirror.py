"""Get headset-mix audio from a Hugging Face copy of AMI when the corpus server is down.

The copy (diarizers-community/ami, CC BY 4.0) stores whole meetings in parquet
files under their original file names. Its validation and test splits hold the
development and test meetings used here.
"""

from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from meeting_intel.prepare import DEV, TEST

REPOSITORY = "diarizers-community/ami"


def main() -> None:
    audio_dir = Path("data/audio")
    audio_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"{meeting}.Mix-Headset.wav" for meeting in DEV + TEST}
    shards = [
        name
        for name in HfApi().list_repo_files(REPOSITORY, repo_type="dataset")
        if name.startswith(("ihm/validation-", "ihm/test-"))
    ]
    for shard in shards:
        missing = {name for name in wanted if not (audio_dir / name).exists()}
        if not missing:
            break
        path = hf_hub_download(REPOSITORY, shard, repo_type="dataset")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1, columns=["audio"]):
            audio = batch.column("audio")[0].as_py()
            name = Path(audio["path"]).name
            if name in missing:
                temporary = audio_dir / f"{name}.part"
                temporary.write_bytes(audio["bytes"])
                temporary.replace(audio_dir / name)
                print(f"saved: {name}", flush=True)
    left = sorted(name for name in wanted if not (audio_dir / name).exists())
    print(f"missing: {left}")


if __name__ == "__main__":
    main()
