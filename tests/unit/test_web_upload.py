"""Tests for the JSON routes around reviews and the sending of PDFs."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rob.web.app import Settings, create_app


def make_pdf(text: str = "Participants were blinded.") -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    content: bytes = document.tobytes()
    document.close()
    return content


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    app = create_app(
        Settings(data_dir=tmp_path, extraction_enabled=False, frontend_dir=tmp_path / "interface")
    )
    with TestClient(app) as running:
        yield running


@pytest.fixture
def review(client: TestClient) -> str:
    response = client.post("/api/reviews", json={"name": "Fratura de quadril", "outcome": "TUG"})
    assert response.status_code == 201
    return str(response.json()["id"])


def send(client: TestClient, review: str, files: list[tuple[str, bytes]]) -> dict[str, object]:
    response = client.post(
        f"/api/reviews/{review}/files",
        files=[("files", (name, content, "application/pdf")) for name, content in files],
    )
    assert response.status_code == 200
    return dict(response.json())


def count(tmp_path: Path, table: str) -> int:
    connection = sqlite3.connect(tmp_path / "app.sqlite3")
    try:
        return int(connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
    finally:
        connection.close()


# ---------------------------------------------------------------- reviews


def test_a_review_is_created_with_its_name_and_outcome(client: TestClient, review: str) -> None:
    listed = client.get("/api/reviews").json()
    assert listed == [
        {
            "id": review,
            "name": "Fratura de quadril",
            "outcome": "TUG",
            "articles": 0,
            "concluded": 0,
        }
    ]


def test_a_review_needs_a_name(client: TestClient) -> None:
    assert client.post("/api/reviews", json={"name": ""}).status_code == 422


def test_the_outcome_can_be_changed(client: TestClient, review: str) -> None:
    changed = client.patch(f"/api/reviews/{review}", json={"outcome": "Dor em 12 semanas"})
    assert changed.json()["outcome"] == "Dor em 12 semanas"
    assert client.get(f"/api/reviews/{review}").json()["review"]["outcome"] == "Dor em 12 semanas"


def test_deleting_a_review_takes_its_articles_and_decisions_but_not_the_files(
    client: TestClient, review: str, tmp_path: Path
) -> None:
    send(client, review, [("a.pdf", make_pdf())])
    other = client.post("/api/reviews", json={"name": "Outra"}).json()["id"]

    assert client.delete(f"/api/reviews/{review}").status_code == 204
    assert [r["id"] for r in client.get("/api/reviews").json()] == [other]
    assert client.get(f"/api/reviews/{review}").status_code == 404
    assert count(tmp_path, "review_article") == 0
    assert len(list((tmp_path / "pdfs").rglob("*.pdf"))) == 1, "the file stays"
    assert client.delete(f"/api/reviews/{review}").status_code == 404


def test_an_unknown_review_says_so(client: TestClient) -> None:
    response = client.get("/api/reviews/nao-existe")
    assert response.status_code == 404
    assert response.json()["detail"] == "Esta revisão não existe."


def test_without_a_key_the_analysis_is_reported_off(client: TestClient, review: str) -> None:
    assert client.get(f"/api/reviews/{review}").json()["analysis"] == "off"


# ---------------------------------------------------------------- sending


def test_the_files_land_on_disk_and_in_the_review(
    client: TestClient, review: str, tmp_path: Path
) -> None:
    outcome = send(client, review, [("Silva-2019.pdf", make_pdf())])

    assert outcome["accepted"] == [{"name": "Silva-2019.pdf", "alreadyInReview": False}]
    stored = list((tmp_path / "pdfs").rglob("*.pdf"))
    assert len(stored) == 1
    assert stored[0].parent.name == stored[0].stem[:2], "content-addressed, two-char prefix"
    articles = client.get(f"/api/reviews/{review}").json()["articles"]
    assert [(a["file"], a["state"]) for a in articles] == [("Silva-2019.pdf", "queued")]
    assert articles[0]["suggestions"] == [None] * 7 and articles[0]["decisions"] == {}


def test_sending_the_same_pdf_twice_stores_one_file(
    client: TestClient, review: str, tmp_path: Path
) -> None:
    content = make_pdf()
    send(client, review, [("a.pdf", content)])
    again = send(client, review, [("copia.pdf", content)])

    assert again["accepted"] == [{"name": "copia.pdf", "alreadyInReview": True}]
    assert len(list((tmp_path / "pdfs").rglob("*.pdf"))) == 1
    assert count(tmp_path, "review_article") == 1


def test_a_refusal_does_not_stop_the_rest_of_the_batch(client: TestClient, review: str) -> None:
    outcome = send(client, review, [("nota.pdf", b"not a pdf"), ("bom.pdf", make_pdf())])

    assert [a["name"] for a in outcome["accepted"]] == ["bom.pdf"]  # type: ignore[union-attr]
    assert outcome["refused"] == [
        {
            "name": "nota.pdf",
            "title": "Este arquivo não parece ser um PDF.",
            "whatToDo": "Confira se o arquivo abre no seu computador e envie novamente.",
        }
    ]


def test_no_message_mentions_implementation(client: TestClient, review: str) -> None:
    outcome = send(client, review, [("nota.pdf", b"not a pdf")])
    text = " ".join(str(value) for item in outcome["refused"] for value in item.values())  # type: ignore[attr-defined]
    for jargon in ("pipeline", "job", "estágio", "raw", "extracted", "prompt", "sha256"):
        assert jargon not in text, jargon


def test_removing_an_article_takes_it_out_of_the_review_only(
    client: TestClient, review: str, tmp_path: Path
) -> None:
    send(client, review, [("a.pdf", make_pdf())])
    article = client.get(f"/api/reviews/{review}").json()["articles"][0]["id"]

    assert client.delete(f"/api/reviews/{review}/articles/{article}").status_code == 204
    assert client.get(f"/api/reviews/{review}").json()["articles"] == []
    assert len(list((tmp_path / "pdfs").rglob("*.pdf"))) == 1, "the file stays"
    assert client.delete(f"/api/reviews/{review}/articles/{article}").status_code == 404


def test_an_article_of_another_review_is_not_reachable(client: TestClient, review: str) -> None:
    send(client, review, [("a.pdf", make_pdf())])
    article = client.get(f"/api/reviews/{review}").json()["articles"][0]["id"]
    other = client.post("/api/reviews", json={"name": "Outra"}).json()["id"]

    assert client.get(f"/api/reviews/{other}/articles/{article}").status_code == 404
    assert client.get(f"/api/reviews/{other}/articles/{article}/pdf").status_code == 404
    assert client.get(f"/api/reviews/{review}/articles/{article}/pdf").content.startswith(b"%PDF")


# ---------------------------------------------------------------- the interface


def test_the_interface_is_served_for_every_page_address(tmp_path: Path) -> None:
    interface = tmp_path / "interface"
    (interface / "assets").mkdir(parents=True)
    (interface / "index.html").write_text("<div id=root></div>")
    (interface / "assets" / "app.js").write_text("console.log(1)")
    app = create_app(Settings(data_dir=tmp_path, extraction_enabled=False, frontend_dir=interface))
    with TestClient(app) as client:
        assert "id=root" in client.get("/").text
        assert client.get("/").headers["cache-control"] == "no-cache"
        assert "id=root" in client.get("/r/qualquer/artigos").text
        assert client.get("/assets/app.js").text == "console.log(1)"
        assert client.get("/api/nao-existe").status_code == 404
        assert client.get("/../app.sqlite3").status_code in (200, 404)
        assert "SQLite" not in client.get("/%2e%2e/app.sqlite3").text


def test_without_a_build_the_server_says_what_to_do(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 503
    assert "npm run build" in response.json()["detail"]
