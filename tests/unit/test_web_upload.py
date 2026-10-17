"""Tests for the first screen: what it says, and what it does with the files."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rob.storage import MAX_BATCH_FILES
from rob.web.app import Settings, create_app


def make_pdf(text: str = "Participants were blinded.") -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    content: bytes = document.tobytes()
    document.close()
    return content


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    app = create_app(Settings(data_dir=tmp_path, extraction_enabled=False))
    with TestClient(app) as running:
        yield running


@pytest.fixture
def review_url(client: TestClient) -> str:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 303
    return response.headers["location"]


def upload(client: TestClient, url: str, files: list[tuple[str, bytes]]) -> str:
    response = client.post(
        url, files=[("files", (name, content, "application/pdf")) for name, content in files]
    )
    assert response.status_code == 200
    return response.text


# ---------------------------------------------------------------- the screen


def test_the_root_opens_a_review_and_redirects(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert re.fullmatch(r"/r/[\w-]{20,}/", response.headers["location"])


def test_the_screen_offers_both_ways_to_send(client: TestClient, review_url: str) -> None:
    """Dragging and choosing are both visible, always."""
    page = client.get(review_url).text

    assert "Envie seus artigos" in page
    assert "Arraste os PDFs para cá" in page
    assert "Escolher arquivos no computador" in page


def test_the_screen_shows_the_address_to_keep(client: TestClient, review_url: str) -> None:
    page = client.get(review_url).text
    assert review_url in page


def test_the_limits_are_stated_before_they_are_hit(client: TestClient, review_url: str) -> None:
    """A limit discovered in an error message is a limit stated too late."""
    page = client.get(review_url).text
    assert f"até {MAX_BATCH_FILES} artigos por vez" in page
    assert "50 MB por arquivo" in page


def test_an_unknown_token_says_so_without_pretending(client: TestClient) -> None:
    response = client.get("/r/nao-existe/")
    assert response.status_code == 404
    assert "Este endereço não existe" in response.text


# ---------------------------------------------------------------- uploading


def visible_text(html: str) -> str:
    """What the reviewer actually reads: no tags, no class names, no comments."""
    without_comments = re.sub(r"<!--.*?-->", " ", html, flags=re.S)
    return re.sub(r"<[^>]+>", " ", without_comments).lower()


def test_no_message_mentions_implementation(client: TestClient, review_url: str) -> None:
    """No pipeline, no job, no raw, no prompt in what she reads."""
    page = upload(client, review_url, [("x.docx", b"PK\x03\x04"), ("bom.pdf", make_pdf())])
    body = visible_text(page.split('<main id="conteudo"')[1])
    for jargon in ("pipeline", "job", "estágio", "raw", "extracted", "prompt", "sha256"):
        assert jargon not in body, jargon


def test_the_files_land_on_disk_and_in_the_review(
    client: TestClient, review_url: str, tmp_path: Path
) -> None:
    upload(client, review_url, [("Silva-2019.pdf", make_pdf())])

    stored = list((tmp_path / "pdfs").rglob("*.pdf"))
    assert len(stored) == 1
    assert stored[0].parent.name == stored[0].stem[:2], "content-addressed, two-char prefix"


def test_sending_the_same_pdf_twice_stores_one_file(
    client: TestClient, review_url: str, tmp_path: Path
) -> None:
    """The screen no longer says so, but the deduplication still happens."""
    content = make_pdf()
    upload(client, review_url, [("a.pdf", content)])
    upload(client, review_url, [("copia.pdf", content)])

    assert len(list((tmp_path / "pdfs").rglob("*.pdf"))) == 1


def big_batch(client: TestClient, url: str) -> str:
    """Send one file over the limit and return the confirmation page."""
    response = client.post(
        url,
        files=[
            ("files", (f"a{n}.pdf", make_pdf(f"estudo {n}"), "application/pdf"))
            for n in range(MAX_BATCH_FILES + 1)
        ],
    )
    assert response.status_code == 200
    return response.text


def queued_tasks(tmp_path: Path) -> int:
    connection = sqlite3.connect(tmp_path / "app.sqlite3")
    try:
        return int(connection.execute("SELECT count(*) FROM task").fetchone()[0])
    finally:
        connection.close()


def articles_in_review(tmp_path: Path) -> int:
    connection = sqlite3.connect(tmp_path / "app.sqlite3")
    try:
        return int(connection.execute("SELECT count(*) FROM review_article").fetchone()[0])
    finally:
        connection.close()


def test_a_batch_over_the_limit_asks_on_a_page_not_in_a_dialog(
    client: TestClient, review_url: str
) -> None:
    """Confirm() has no controllable focus or contrast and leaves no history."""
    page = big_batch(client, review_url)

    assert "Você está enviando 51 artigos" in page
    assert "Voltar sem enviar" in page


def test_asking_stores_the_files_but_queues_nothing(
    client: TestClient, review_url: str, tmp_path: Path
) -> None:
    """Storing costs disk; only queueing costs money, so only that is gated."""
    big_batch(client, review_url)

    assert len(list((tmp_path / "pdfs").rglob("*.pdf"))) == MAX_BATCH_FILES + 1
    assert queued_tasks(tmp_path) == 0
    assert articles_in_review(tmp_path) == 0


def test_confirming_enrols_every_file_without_re_sending_it(
    client: TestClient, review_url: str, tmp_path: Path
) -> None:
    """The bug this replaced: the files were read, then dropped, then lost."""
    page = big_batch(client, review_url)
    hashes = re.findall(r'name="sha256" value="([0-9a-f]{64})"', page)
    assert len(hashes) == MAX_BATCH_FILES + 1

    response = client.post(review_url, data={"confirmed": "sim", "sha256": hashes})

    assert response.status_code == 200
    assert queued_tasks(tmp_path) == MAX_BATCH_FILES + 1
    assert articles_in_review(tmp_path) == MAX_BATCH_FILES + 1


def test_going_back_without_sending_leaves_the_review_empty(
    client: TestClient, review_url: str, tmp_path: Path
) -> None:
    """The files stay on disk — content-addressed, so a later send reuses them."""
    big_batch(client, review_url)

    assert queued_tasks(tmp_path) == 0
    assert articles_in_review(tmp_path) == 0
    assert len(list((tmp_path / "pdfs").rglob("*.pdf"))) == MAX_BATCH_FILES + 1


def test_a_hash_with_no_file_behind_it_is_ignored(
    client: TestClient, review_url: str, tmp_path: Path
) -> None:
    """Otherwise a crafted form would register an article for bytes nobody sent."""
    response = client.post(review_url, data={"confirmed": "sim", "sha256": ["0" * 64, "f" * 64]})

    assert response.status_code == 200
    assert queued_tasks(tmp_path) == 0
    assert articles_in_review(tmp_path) == 0


def test_the_signature_is_on_every_screen(client: TestClient, review_url: str) -> None:
    page = client.get(review_url).text
    assert "Realização" in page
    assert "unifesp.png" in page and "telus.png" in page and "usp.png" in page


def test_the_stylesheet_is_served(client: TestClient) -> None:
    response = client.get("/static/system.css")
    assert response.status_code == 200
    assert "--forest" in response.text


def test_the_drag_script_is_served_and_wired(client: TestClient, review_url: str) -> None:
    """Dragging needs JS: a <label> is not a drop target for its file input."""
    page = client.get(review_url).text
    assert '<script src="/static/upload.js">' in page
    assert 'id="escolhidos"' in page, "the script needs somewhere to report the selection"

    script = client.get("/static/upload.js")
    assert script.status_code == 200
    assert "dataTransfer.files" in script.text


def test_the_page_still_sends_without_javascript(
    client: TestClient, review_url: str, tmp_path: Path
) -> None:
    """The form is the mechanism; the script is convenience. This is the proof."""
    upload(client, review_url, [("Silva-2019.pdf", make_pdf())])
    assert len(list((tmp_path / "pdfs").rglob("*.pdf"))) == 1


def test_the_selection_appears_inside_the_box(client: TestClient, review_url: str) -> None:
    """One item per file, with its name, where the files were dropped."""
    page = client.get(review_url).text
    box = page.split('class="dropzone"')[1].split("</label>")[0]
    assert 'id="escolhidos"' in box, "the list belongs inside the drop area"


def test_the_count_is_announced_but_not_shown(client: TestClient, review_url: str) -> None:
    """On screen the list is the answer; the count exists for who hears it."""
    page = client.get(review_url).text
    assert re.search(r'id="contagem"[^>]*class="visually-hidden"[^>]*aria-live="polite"', page)


def test_choosing_files_replaces_the_instructions(client: TestClient) -> None:
    """The box changes subject: what to do gives way to what you did."""
    css = client.get("/static/system.css").text
    assert ".dropzone--filled .dropzone__prompt" in css
    assert ".dropzone--filled .help" in css

    script = client.get("/static/upload.js").text
    assert 'classList.toggle("dropzone--filled"' in script


def test_the_only_icon_carries_no_library(client: TestClient) -> None:
    """Bars icons because of the library they bring. This one is drawn."""
    script = client.get("/static/upload.js").text
    assert "createElementNS" in script
    assert "aria-hidden" in script, "the icon is decoration; the name is the content"


def test_the_typeface_is_served(client: TestClient) -> None:
    """Served locally: the application runs offline on localhost."""
    response = client.get("/static/fonts/AtkinsonHyperlegible-Regular-latin.woff2")
    assert response.status_code == 200
    assert response.content[:4] == b"wOF2"
