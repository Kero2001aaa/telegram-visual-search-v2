from app.core.security import constant_time_password_check, issue_access_cookie, verify_access_cookie


def test_signed_cookie_round_trip_and_tamper_detection():
    key = "0123456789abcdef0123456789abcdef"
    token = issue_access_cookie(key, 300)
    assert verify_access_cookie(token, key)
    assert not verify_access_cookie(token + "x", key)
    assert not verify_access_cookie(token, "different-key-0123456789abcdef")


def test_expired_cookie_is_rejected():
    key = "0123456789abcdef0123456789abcdef"
    token = issue_access_cookie(key, -1)
    assert not verify_access_cookie(token, key)


def test_password_check_requires_nonempty_expected_secret():
    assert constant_time_password_check("correct", "correct")
    assert not constant_time_password_check("wrong", "correct")
    assert not constant_time_password_check("anything", "")


def test_content_security_policy_allows_wasm_without_general_eval():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        response = client.get("/health")

    csp = response.headers["content-security-policy"]
    script_src = next(part for part in csp.split(";") if part.strip().startswith("script-src"))
    assert "'wasm-unsafe-eval'" in script_src
    assert "'unsafe-eval'" not in script_src
