import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from starlette.testclient import TestClient

from sfagent.auth import AuthError, ClientCredentials, JwtBearer
from sfagent.mock_org import OrgState, create_app

BASE = "https://mock-org.my.salesforce.com"


@pytest.fixture
def keys():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    public = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    return private, public


def test_jwt_bearer_assertion_claims(keys):
    private, public = keys
    flow = JwtBearer(BASE, "mock-client-id", "integration@harbor-supply.example", private)
    claims = jwt.decode(flow.assertion(now=time.time()), public, algorithms=["RS256"], audience="https://login.salesforce.com")
    assert claims["iss"] == "mock-client-id" and claims["sub"] == "integration@harbor-supply.example"
    assert 0 < claims["exp"] - time.time() <= 180


def test_jwt_bearer_against_the_mock_org(keys):
    private, public = keys
    http = TestClient(create_app(OrgState(jwt_public_key=public)), base_url=BASE)
    token = JwtBearer(BASE, "mock-client-id", "integration@harbor-supply.example", private).fetch(http)
    assert token.instance_url == BASE
    with pytest.raises(AuthError, match="invalid_grant"):
        JwtBearer(BASE, "mock-client-id", "someone.else@example.com", private).fetch(http)


def test_client_credentials_rejects_a_bad_secret():
    http = TestClient(create_app(), base_url=BASE)
    assert ClientCredentials(BASE, "mock-client-id", "mock-client-secret").fetch(http).access_token
    with pytest.raises(AuthError, match="invalid_client"):
        ClientCredentials(BASE, "mock-client-id", "wrong").fetch(http)


def test_secrets_stay_out_of_reprs():
    http = TestClient(create_app(), base_url=BASE)
    flow = ClientCredentials(BASE, "mock-client-id", "mock-client-secret")
    token = flow.fetch(http)
    assert "mock-client-secret" not in repr(flow)
    assert token.access_token not in repr(token)
