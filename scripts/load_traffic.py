"""Generate a little synthetic traffic so the Grafana dashboard has data.

Sends a mix of valid and invalid requests. Uses only synthetic values sampled
within documented ranges - no real patient records.

    python scripts/load_traffic.py --url http://localhost:8000 --n 200
"""

from __future__ import annotations

import argparse
import random
import time

import httpx


def random_patient(rng: random.Random) -> dict:
    return {
        "age": rng.randint(30, 77),
        "sex": rng.choice([0, 1]),
        "cp": rng.choice([1, 2, 3, 4]),
        "trestbps": rng.randint(95, 190),
        "chol": rng.randint(130, 400),
        "fbs": rng.choice([0, 1]),
        "restecg": rng.choice([0, 1, 2]),
        "thalach": rng.randint(90, 200),
        "exang": rng.choice([0, 1]),
        "oldpeak": round(rng.uniform(0, 5), 1),
        "slope": rng.choice([1, 2, 3]),
        "ca": rng.choice([0, 1, 2, 3]),
        "thal": rng.choice([3, 6, 7]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--invalid-share", type=float, default=0.1)
    args = parser.parse_args()
    rng = random.Random(7)
    codes: dict[int, int] = {}
    with httpx.Client(base_url=args.url, timeout=5) as client:
        for _ in range(args.n):
            payload = random_patient(rng)
            if rng.random() < args.invalid_share:
                payload["cp"] = 9  # out of domain -> 422
            r = client.post("/predict", json=payload)
            codes[r.status_code] = codes.get(r.status_code, 0) + 1
            time.sleep(0.05)
    print(f"Sent {args.n} requests to {args.url}: status counts {codes}")


if __name__ == "__main__":
    main()
