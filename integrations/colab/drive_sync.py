"""Google Drive API v3 Sync Client for Colab Notebooks, Datasets, Models & Drift Reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"


class GoogleDriveSyncClient:
    """
    Uploads generated Colab notebooks (.ipynb), datasets, and trained model artifacts into
    the authenticated user's Google Drive using their scoped OAuth2 access token (`drive.file`).
    Returns direct `https://colab.research.google.com/drive/<file_id>` launch URLs.
    """

    def ensure_workspace_folder(self, access_token: str, folder_name: str = "CapabilityOS_MLOps") -> str:
        headers = {"Authorization": f"Bearer {access_token}"}
        with httpx.Client(timeout=20.0) as client:
            query = f"name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
            resp = client.get(DRIVE_FILES_URL, params={"q": query, "fields": "files(id, name)"}, headers=headers)
            resp.raise_for_status()
            files = resp.json().get("files", [])
            if files:
                return files[0]["id"]

            create_resp = client.post(
                DRIVE_FILES_URL,
                headers={**headers, "Content-Type": "application/json"},
                json={"name": folder_name, "mimeType": "application/vnd.google-apps.folder"},
            )
            create_resp.raise_for_status()
            return create_resp.json()["id"]

    def upload_file(
        self,
        access_token: str,
        local_path: str | Path,
        folder_id: str | None = None,
        mime_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        path = Path(local_path)
        metadata: dict[str, Any] = {"name": path.name}
        if folder_id:
            metadata["parents"] = [folder_id]

        headers = {"Authorization": f"Bearer {access_token}"}
        boundary = "capability_os_drive_boundary_7f3a"
        file_bytes = path.read_bytes()

        body = (
            f"--{boundary}\r\n"
            f"Content-Type: application/json; charset=UTF-8\r\n\r\n"
            f"{json.dumps(metadata)}\r\n"
            f"--{boundary}\r\n"
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{DRIVE_UPLOAD_URL}?uploadType=multipart&fields=id,name,webViewLink",
                headers={**headers, "Content-Type": f"multipart/related; boundary={boundary}"},
                content=body,
            )
            resp.raise_for_status()
            data = resp.json()

        file_id = data["id"]
        colab_url = (
            f"https://colab.research.google.com/drive/{file_id}"
            if path.suffix.lower() == ".ipynb"
            else data.get("webViewLink", "")
        )
        return {
            "synced": True,
            "file_id": file_id,
            "name": data.get("name", path.name),
            "web_view_link": data.get("webViewLink", ""),
            "colab_url": colab_url,
        }

    def sync_notebook_for_colab(
        self,
        local_notebook_path: str | Path,
        access_token: str | None = None,
        folder_id: str | None = None,
    ) -> dict[str, Any]:
        """Upload a .ipynb notebook to Drive if OAuth access token exists, else return local download info."""
        path = Path(local_notebook_path)
        if not access_token:
            return {
                "synced": False,
                "mode": "local_export_ready",
                "local_path": str(path.resolve()),
                "colab_url": "https://colab.research.google.com/#create=true",
                "instructions": (
                    "Download the generated .ipynb notebook and upload it to Google Colab "
                    "(File -> Upload notebook), or connect a Google OAuth token with Drive access "
                    "for automatic 1-click Drive sync."
                ),
            }
        try:
            fid = folder_id or self.ensure_workspace_folder(access_token)
            res = self.upload_file(
                access_token=access_token,
                local_path=path,
                folder_id=fid,
                mime_type="application/vnd.google.colaboratory",
            )
            res["folder_id"] = fid
            res["mode"] = "google_drive_synced"
            return res
        except Exception as exc:
            return {
                "synced": False,
                "mode": "drive_sync_fallback",
                "local_path": str(path.resolve()),
                "colab_url": "https://colab.research.google.com/#create=true",
                "error": str(exc),
            }
