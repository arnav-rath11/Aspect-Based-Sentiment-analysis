import io

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture()
def client(trained_engine):
    return TestClient(main.app)


def test_health(client):
    assert client.get("/health").json()["models_loaded"] is True


def test_analyze_negation_and_confidence(client):
    r = client.post("/analyze", json={"review": "The battery is not bad at all.", "compare": True})
    assert r.status_code == 200
    body = r.json()
    battery = body["aspects"]["battery"]
    assert battery["label"] in {"good", "avg"}
    assert battery["negated"] is True
    assert 0.0 <= battery["confidence"] <= 1.0
    assert battery["legacy_label"] == "bad"            # the old rules got this one wrong
    roles = {t["r"] for c in body["explain"] for t in c["tokens"]}
    assert "cue" in roles and "flip_neg" in roles


def test_analyze_validation(client):
    assert client.post("/analyze", json={"review": ""}).status_code == 422
    assert client.post("/analyze", json={"review": "x" * 6000}).status_code == 422


def test_batch_uses_all_columns(client):
    rows = ["Product Name,Brand Name,Price,Rating,Reviews,Review Votes"]
    for i in range(80):
        brand = ["Acme", "Zed"][i % 2]
        text = "The battery is not good. The camera is great." if i % 4 else "The battery is great."
        rating = 5 if i % 10 == 0 else 4                      # a few 5-star reviews that read negative
        rows.append(f'Phone {i % 5},{brand},{50 + i * 5},{rating},"{text}",{i % 7}')
    csv = "\n".join(rows)
    r = client.post("/batch", files={"file": ("r.csv", io.BytesIO(csv.encode()), "text/csv")},
                    data={"column": "Reviews", "max_rows": "80"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["detected"]["brand"] == "Brand Name" and body["detected"]["votes"] == "Review Votes"
    assert body["n_reviews"] == 80
    assert {a["aspect"] for a in body["aspects"]} >= {"battery", "camera"}
    assert len(body["confidence_hist"]) == 10
    assert {b["name"] for b in body["brands"]} == {"Acme", "Zed"}
    assert sum(sum(v.values()) for v in body["rating_matrix"].values()) == 80
    assert len(body["price_bands"]) >= 2
    assert body["mismatch"]["rated"] == 80
    assert all("weighted_score" in a for a in body["aspects"])
    assert body["insights"], "expected plain-language insights"
    assert body["helpful_complaints"] and body["helpful_complaints"][0]["votes"] > 0


def test_batch_text_only_csv_still_works(client):
    csv = "Reviews\n" + "\n".join("The battery is not good." for _ in range(30))
    r = client.post("/batch", files={"file": ("r.csv", io.BytesIO(csv.encode()), "text/csv")},
                    data={"column": "Reviews"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["brands"] == [] and body["rating_matrix"] == {} and body["price_bands"] == []


def test_batch_missing_column(client):
    r = client.post("/batch", files={"file": ("r.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")},
                    data={"column": "Reviews"})
    assert r.status_code == 400 and "Available" in r.json()["detail"]


def test_503_without_models(client, trained_engine, monkeypatch):
    monkeypatch.setattr(trained_engine, "overall_model", None)
    assert client.post("/analyze", json={"review": "ok"}).status_code == 503


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(main, "RATE_LIMIT_PER_MIN", 3)
    main._hits.clear()
    codes = [client.post("/analyze", json={"review": "The battery is bad."}).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]
    main._hits.clear()


def test_health_reports_confidence_mode(client):
    assert client.get("/health").json()["aspect_confidence"] in {"heuristic", "calibrated"}
