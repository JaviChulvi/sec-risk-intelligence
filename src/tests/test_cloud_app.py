import base64
import json
import shutil
from pathlib import Path

import pytest

from cloud.app import USERS_KEY, App, DirStore, StoreConflict, new_user_record

ROOT = Path(__file__).resolve().parents[2]
HOST = "abc.lambda-url.eu-west-1.on.aws"
NEWS = "calibration_sample_40.csv"
TRANSITIONS = "annual_risk_transition_pilot_24.csv"


@pytest.fixture()
def app(tmp_path):
    data = tmp_path / "bucket"
    shutil.copytree(ROOT / "news-calibration" / "samples", data / "news" / "samples")
    (data / "transitions").mkdir(parents=True)
    source = ROOT / "risk-transition-calibration" / "v2"
    for name in (TRANSITIONS, TRANSITIONS.replace(".csv", "_higinio.csv")):
        shutil.copy(source / name, data / "transitions" / name)
    store = DirStore(data)
    users = {name.lower(): new_user_record(name, f"pw-{name}") for name in ("Hugo", "Higinio")}
    store.put(USERS_KEY, json.dumps(users).encode(), expected_etag=None)
    return App(store, tmp_path / "work")


def call(app, method, path, *, query="", body=None, cookies=(), origin=f"https://{HOST}", form=False):
    event = {
        "requestContext": {"http": {"method": method}},
        "rawPath": path,
        "rawQueryString": query,
        "headers": {"host": HOST, **({"origin": origin} if origin else {})},
        "cookies": list(cookies),
    }
    if body is not None:
        event["body"] = body if form else json.dumps(body)
    result = app.handle(event)
    result["text"] = base64.b64decode(result["body"]).decode()
    return result


def login(app, name):
    result = call(app, "POST", "/login", body=f"username={name}&password=pw-{name}", form=True)
    assert result["statusCode"] == 303
    return [result["cookies"][0].split(";")[0]]


def test_requires_login(app):
    assert call(app, "GET", "/")["headers"]["Location"] == "/login"
    assert call(app, "GET", "/api/samples")["statusCode"] == 401
    assert call(app, "GET", "/app.js")["statusCode"] == 303
    assert call(app, "POST", "/api/annotations", body={})["statusCode"] == 401
    assert call(app, "POST", "/login", body="username=hugo&password=bad", form=True)["statusCode"] == 401
    assert call(app, "GET", "/", cookies=["calibration_session=forged.00"])["statusCode"] == 303


def test_rejects_cross_origin_posts(app):
    result = call(app, "POST", "/login", body="username=Hugo&password=pw-Hugo", form=True, origin="https://evil.example")
    assert result["statusCode"] == 403


def test_pages_and_samples_after_login(app):
    cookies = login(app, "Hugo")
    page = call(app, "GET", "/transitions", cookies=cookies)
    assert page["statusCode"] == 200 and "Cerrar sesión" in page["text"]
    assert "position:fixed" not in page["text"]  # the bar must never cover page controls
    assert call(app, "GET", "/calibration-core.js", cookies=cookies)["statusCode"] == 200
    # transitions.js imports these shared modules; a missing route breaks the hosted view.
    for module in ("/factor-cards.js", "/review-page.js"):
        assert call(app, "GET", module, cookies=cookies)["statusCode"] == 200
    news = json.loads(call(app, "GET", "/api/samples", cookies=cookies)["text"])
    assert news == {"samples": [NEWS], "reviewers": ["Hugo"]}
    transitions = json.loads(call(app, "GET", "/api/transitions/samples", cookies=cookies)["text"])
    assert transitions["samples"] == [TRANSITIONS]


def test_reviewer_only_reads_and_writes_own_annotations(app):
    cookies = login(app, "Hugo")
    other = call(app, "GET", "/api/transitions/sample", query=f"name={TRANSITIONS}&reviewer=Higinio", cookies=cookies)
    assert other["statusCode"] == 403
    mine = json.loads(
        call(app, "GET", "/api/transitions/sample", query=f"name={TRANSITIONS}&reviewer=Hugo", cookies=cookies)["text"]
    )
    assert {row["review_status"] for row in mine["rows"]} == {"pending"}
    payload = {"id": mine["id"], "filename": TRANSITIONS, "reviewer": "Higinio", "rows": mine["rows"], "revision": ""}
    assert call(app, "POST", "/api/transitions/annotations", body=payload, cookies=cookies)["statusCode"] == 403


def test_save_roundtrip_and_stale_revision(app):
    cookies = login(app, "Hugo")
    query = f"name={NEWS}&reviewer=Hugo"
    sample = json.loads(call(app, "GET", "/api/sample", query=query, cookies=cookies)["text"])
    row = sample["rows"][0]
    row.update(
        review_status="reviewed", relevant_risk_news="false", company_relevance="false",
        noise_type="other_company", notes="Trata de otra empresa.",
    )
    payload = {"id": sample["id"], "filename": NEWS, "reviewer": "Hugo", "rows": sample["rows"], "revision": ""}
    saved = call(app, "POST", "/api/annotations", body=payload, cookies=cookies)
    assert saved["statusCode"] == 200
    again = json.loads(call(app, "GET", "/api/sample", query=query, cookies=cookies)["text"])
    assert again["rows"][0]["noise_type"] == "other_company"
    assert again["revision"] == json.loads(saved["text"])["revision"]
    assert call(app, "POST", "/api/annotations", body=payload, cookies=cookies)["statusCode"] == 409
    assert (app.news.store.root / "news" / "annotations" / "calibration_sample_40_hugo.csv").exists()


def test_factor_index_and_existing_annotations(app):
    cookies = login(app, "Higinio")
    mine = json.loads(
        call(app, "GET", "/api/transitions/sample", query=f"name={TRANSITIONS}&reviewer=Higinio", cookies=cookies)["text"]
    )
    assert any(row["review_status"] == "reviewed" for row in mine["rows"])
    index = call(app, "GET", "/api/transitions/factor-index", query=f"name={TRANSITIONS}&index=0", cookies=cookies)
    assert index["statusCode"] == 200


def test_store_put_is_conditional(tmp_path):
    store = DirStore(tmp_path)
    store.put("a/b.csv", b"1", expected_etag=None)
    with pytest.raises(StoreConflict):
        store.put("a/b.csv", b"2", expected_etag=None)
    store.put("a/b.csv", b"2", expected_etag=store.get("a/b.csv")[1])
