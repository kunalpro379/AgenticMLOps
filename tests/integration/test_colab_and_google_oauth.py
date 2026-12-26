"""Integration tests for Google OAuth 2.0 + PKCE, Colab Session Pairing, Bootstrap .ipynb, and Remote Worker Security."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from apps.api.main import create_app


def test_google_oauth_pkce_and_colab_pairing_lifecycle(tmp_path):
    app = create_app(database_url=f"sqlite:///{tmp_path / 'colab_int.db'}")
    with TestClient(app) as client:
        # 1. Google OAuth 2.0 + PKCE login URL contract
        login_resp = client.get("/api/v1/auth/google/login")
        assert login_resp.status_code == 200
        login_data = login_resp.json()
        assert "https://accounts.google.com/o/oauth2/v2/auth" in login_data["authorization_url"]
        assert "code_challenge_method=S256" in login_data["authorization_url"]
        assert "drive.file" in login_data["authorization_url"]

        # 2. Connect Google account in local workspace mode
        conn_resp = client.post(
            "/api/v1/auth/google/connect-local",
            json={"email": "founder@gmail.com", "name": "Founder"},
        )
        assert conn_resp.status_code == 201
        assert conn_resp.json()["email"] == "founder@gmail.com"

        sess_check = client.get("/api/v1/auth/google/session").json()
        assert sess_check["connected"] is True
        assert sess_check["session"]["email"] == "founder@gmail.com"

        # 3. Provision a Google Colab session & verify valid nbformat 4 GPU .ipynb download
        cs_resp = client.post(
            "/api/v1/colab/sessions",
            headers={"X-Actor-Role": "engineer"},
            json={"instance_name": "colab-a100-prod", "accelerator_type": "GPU"},
        )
        assert cs_resp.status_code == 201
        cs = cs_resp.json()
        session_id = cs["session_id"]
        pair_token = cs["pair_token"]
        assert pair_token.startswith("cos_colab_")
        assert cs["user_email"] == "founder@gmail.com"

        nb_resp = client.get(f"/api/v1/colab/sessions/{session_id}/bootstrap.ipynb")
        assert nb_resp.status_code == 200
        nb_json = json.loads(nb_resp.text)
        assert nb_json["nbformat"] == 4
        assert nb_json["metadata"]["accelerator"] == "GPU"
        assert len(nb_json["cells"]) >= 4

        # 4. Invalid pair token MUST be rejected with 403
        bad_reg = client.post(
            f"/api/v1/colab/sessions/{session_id}/register",
            headers={"X-Colab-Pair-Token": "wrong_token"},
            json={"gpu_name": "Tesla T4"},
        )
        assert bad_reg.status_code == 403

        # 5. Valid Colab instance registers GPU hardware & sends heartbeat
        ok_reg = client.post(
            f"/api/v1/colab/sessions/{session_id}/register",
            headers={"X-Colab-Pair-Token": pair_token},
            json={"gpu_name": "NVIDIA A100-SXM4-40GB", "gpu_memory_gb": 40.0, "ram_gb": 83.5},
        )
        assert ok_reg.status_code == 200
        assert ok_reg.json()["status"] == "connected"
        assert ok_reg.json()["gpu_name"] == "NVIDIA A100-SXM4-40GB"

        hb = client.post(
            f"/api/v1/colab/sessions/{session_id}/heartbeat",
            headers={"X-Colab-Pair-Token": pair_token},
            json={"gpu_util_pct": 12},
        )
        assert hb.status_code == 200
        assert hb.json()["status"] == "connected"

        # 6. Hybrid discovery finds new Colab MLOps capabilities
        disc = client.post(
            "/api/v1/discovery/search",
            json={"query": "google colab remote gpu stacking ensemble", "top_k": 5},
        ).json()
        names = [r["name"] for r in disc["results"]]
        assert "mlops_colab_remote_train" in names

        # 7. Disconnect Google session cleanly
        logout = client.post("/api/v1/auth/google/logout")
        assert logout.status_code == 200
        assert client.get("/api/v1/auth/google/session").json()["connected"] is False
