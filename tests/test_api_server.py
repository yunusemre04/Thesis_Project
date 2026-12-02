"""End-to-end integration tests for FastAPI FL server (compressed + multi-client SecAgg + HEMS)."""

import base64
import numpy as np
from fastapi.testclient import TestClient

from api_server.main import app, manager
from fl_core.compression import AdaptiveUpdateCompressor, generate_shared_subspace_indices
from fl_core.secagg import (
    RING_MODULUS,
    SecAggClientState,
    derive_pairwise_seed,
    encode_fixed_point,
    prg_expand,
    shamir_split,
)

client = TestClient(app)


def test_model_info_and_dl_prediction():
    r = client.get("/api/v2/model/info")
    assert r.status_code == 200
    info = r.json()
    assert info["model_summary"]["trainable_params"] == 37094

    window = np.zeros((9, 128), dtype=np.float32).tolist()
    rp = client.post("/api/v2/dl/predict", json={"window": window})
    assert rp.status_code == 200
    assert rp.json()["server_inference_ms"] >= 0.0


def test_compressed_multi_client_round():
    rnd = manager.round_id
    sub = generate_shared_subspace_indices(manager.total_params, keep_ratio=0.50, round_idx=rnd, seed=42)
    comp = AdaptiveUpdateCompressor(manager.total_params, mode="shared_subspace", keep_ratio=0.50, bits=16)

    d1 = np.ones(manager.total_params, dtype=np.float32) * 0.001
    d2 = np.ones(manager.total_params, dtype=np.float32) * 0.003
    w1, _, _ = comp.compress("dev1", d1, shared_indices=sub)
    w2, _, _ = comp.compress("dev2", d2, shared_indices=sub)

    r1 = client.post("/api/v2/fl/submit_compressed", json={
        "client_id": "dev1", "payload_b64": base64.b64encode(w1).decode("ascii"), "num_samples": 100
    })
    assert r1.status_code == 200 and r1.json()["aggregated"] is False

    r2 = client.post("/api/v2/fl/submit_compressed", json={
        "client_id": "dev2", "payload_b64": base64.b64encode(w2).decode("ascii"), "num_samples": 300
    })
    assert r2.status_code == 200 and r2.json()["aggregated"] is True
    assert r2.json()["total_samples"] == 400


def test_secagg_rest_round_with_one_dropped_client():
    rnd = manager.round_id
    sub = generate_shared_subspace_indices(manager.total_params, keep_ratio=0.50, round_idx=rnd, seed=42)
    m = len(sub)

    cids = ["m0", "m1", "m2", "m3"]
    states = {i: SecAggClientState(i, cid) for i, cid in enumerate(cids)}

    # 1. Register all 4 clients
    pubkeys = {}
    for i, st in states.items():
        r = client.post("/api/v2/fl/secagg/register", json={
            "client_id": st.client_id,
            "pubkey_b64": base64.b64encode(st.pk_bytes).decode("ascii"),
        })
        assert r.status_code == 200
        pubkeys[i] = st.pk_bytes
        t = r.json()["threshold_t"]

    # 2. Local Shamir sharing
    for u, st in states.items():
        sk_sh = shamir_split(int.from_bytes(st.sk_bytes, "big"), threshold=t, num_shares=4)
        b_sh = shamir_split(int.from_bytes(st.self_seed_bytes, "big"), threshold=t, num_shares=4)
        for v in range(4):
            states[v].received_sk_shares[u] = sk_sh[v]
            states[v].received_b_shares[u] = b_sh[v]

    # 3. Client m3 drops out; m0, m1, m2 submit masked weighted vectors
    survivors = [0, 1, 2]
    dropped = [3]
    for u in survivors:
        st = states[u]
        x_u = encode_fixed_point(np.full(m, 0.002 * 100, dtype=np.float32))
        mask = prg_expand(st.self_seed_bytes, m, rnd)
        for v in range(4):
            if v == u:
                continue
            s_uv = derive_pairwise_seed(st.sk, pubkeys[v])
            p_uv = prg_expand(s_uv, m, rnd)
            mask = (mask + p_uv) % RING_MODULUS if v > u else (mask - p_uv) % RING_MODULUS
        y_u = ((x_u + mask) % RING_MODULUS).astype(np.uint32)
        rs = client.post("/api/v2/fl/secagg/submit", json={
            "client_id": st.client_id,
            "masked_ring_b64": base64.b64encode(y_u.tobytes()).decode("ascii"),
            "num_samples": 100,
        })
        assert rs.status_code == 200

    # 4. Survivors submit unmasking shares
    for v in survivors:
        b_map = {cids[u]: list(states[v].received_b_shares[u]) for u in survivors}
        sk_map = {cids[d]: list(states[v].received_sk_shares[d]) for d in dropped}
        ru = client.post("/api/v2/fl/secagg/unmask", json={"b_shares": b_map, "sk_shares": sk_map})
        assert ru.status_code == 200

    # 5. Finalize round
    rf = client.post("/api/v2/fl/secagg/finalize")
    assert rf.status_code == 200
    assert rf.json()["aggregated"] is True
    assert rf.json()["total_samples"] == 300


def test_live_hems_telemetry_dynamic():
    r_sit = client.post("/api/v2/hems/telemetry", json={"activity": "SITTING", "t_out_c": 33.0, "season": "cooling"})
    r_wlk = client.post("/api/v2/hems/telemetry", json={"activity": "WALKING", "t_out_c": 33.0, "season": "cooling"})
    assert r_sit.status_code == 200 and r_wlk.status_code == 200
    assert r_sit.json()["optimal_setpoint_c"] > r_wlk.json()["optimal_setpoint_c"]
