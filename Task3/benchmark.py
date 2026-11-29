"""Quick load test against a running API.  Usage: python benchmark.py [http://localhost:8000] [n_requests] [concurrency]"""
import asyncio, statistics, sys, time
import httpx

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
CONC = int(sys.argv[3]) if len(sys.argv) > 3 else 32
R = {"product_type": "L", "air_temperature_k": 298.1, "process_temperature_k": 308.6,
     "rotational_speed_rpm": 1551, "torque_nm": 42.8, "tool_wear_min": 50}


async def main():
    async with httpx.AsyncClient(base_url=URL, timeout=30, limits=httpx.Limits(max_connections=CONC)) as c:
        lat = []
        for _ in range(100):                                   # sequential latency
            t = time.perf_counter(); (await c.post("/predict", json=R)).raise_for_status(); lat.append((time.perf_counter() - t) * 1000)
        lat.sort(); print(f"sequential /predict latency: p50={statistics.median(lat):.1f} ms  p95={lat[94]:.1f} ms")
        sem = asyncio.Semaphore(CONC)

        async def one():
            async with sem:
                (await c.post("/predict", json=R)).raise_for_status()
        t = time.perf_counter(); await asyncio.gather(*[one() for _ in range(N)]); dt = time.perf_counter() - t
        print(f"concurrent /predict: {N} requests, concurrency {CONC}: {N / dt:.0f} req/s")
        t = time.perf_counter(); r = await c.post("/predict/batch", json={"readings": [R] * 1000}); r.raise_for_status(); dt = time.perf_counter() - t
        print(f"/predict/batch 1000 readings: {dt * 1000:.0f} ms  ({1000 / dt:.0f} readings/s)")

asyncio.run(main())
