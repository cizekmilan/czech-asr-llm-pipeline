#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-01-28

from typing import Optional


def truncate(text: Optional[str], limit: int = 80, suffix: str = "...") -> str:
    """
    Bezpečně zkrátí text pro logování nebo debug výpisy.

    Vlastnosti:
    - akceptuje i None (např. chybějící ASR / LLM výstup)
    - nikdy nevyhodí výjimku
    - pokud je text delší než `limit`, připojí `...`
    """

    if not text:
        return ""

    return text[:limit] + (suffix if len(text) > limit else "")


def is_redis_available(*, host: str = "localhost", port: int = 6379, db: int = 0, timeout: float = 1.0) -> bool:
    """
    Ověří dostupnost Redis serveru pomocí PING.

    Funkce slouží pro health-check a infrastrukturní diagnostiku.
    Netestuje žádnou aplikační logiku (fronty, joby apod.).

    Návratová hodnota:
    - True  → Redis odpověděl na PING
    - False → Redis je nedostupný nebo došlo k chybě
    """
    try:
        import redis

        r = redis.Redis(
            host=host,
            port=port,
            db=db,
            socket_connect_timeout=timeout,
            socket_timeout=timeout,
        )
        return bool(r.ping())
    except Exception:
        return False


def get_workers_status(unit_glob: str) -> tuple[int, int]:
    """
    Zjistí stav workerů podle systemd runtime jednotek.

    Návratová hodnota:
        (running, total)

    - running: počet běžících workerů
    - total:   počet existujících worker instancí (active + inactive + failed)

    Poznámka:
    - zahrnuje pouze instance, které byly alespoň jednou spuštěny
    """
    import subprocess

    running = 0
    total = 0

    try:
        out = subprocess.check_output(
            [
                "systemctl",
                "list-units",
                unit_glob,
                "--all",
                "--no-legend",
                "--no-pager",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )

        for line in out.splitlines():
            if not line.strip():
                continue

            total += 1

            parts = line.split()
            # sloupec ACTIVE je typicky 3.
            # <unit> <loaded> <active> <sub> ...
            if len(parts) >= 4 and parts[2] == "active" and parts[3] == "running":
                running += 1

    except Exception:
        return 0, 0

    return running, total


def print_cuda_debug_info() -> None:
    """
    Vypíše diagnostické informace o CUDA / GPU prostředí.
    """
    import torch
    import ctranslate2
    from importlib.metadata import version

    print("=" * 60)
    print("CUDA / ASR DEBUG INFO")
    print("=" * 60)

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Built with CUDA: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")

    if torch.cuda.is_available():
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(
                f"  GPU {i}: {props.name} "
                f"(SM {props.major}.{props.minor}, "
                f"{props.total_memory / 1024**3:.2f} GB)"
            )

    print(f"CT2 CUDA devices: {ctranslate2.get_cuda_device_count()}")

    for pkg in ["numpy", "transformers", "ctranslate2", "faster-whisper", "pyannote.audio"]:
        try:
            print(f"{pkg} version: {version(pkg)}")
        except Exception:
            pass

    print("=" * 60)
