import numpy as np

from app import create_app


class ExampleModel:
    classes_ = np.array([0, 1])

    def predict(self, messages):
        return np.array([1])

    def predict_proba(self, messages):
        return np.array([[0.1, 0.9]])


def test_home_and_prediction():
    client = create_app(model=ExampleModel()).test_client()
    assert client.get("/").status_code == 200
    response = client.post("/", data={"message": "<script>example</script>"})
    assert response.status_code == 200
    assert b"Likely spam" in response.data
    assert b"90.0%" in response.data
    assert b"<script>example</script>" not in response.data


def test_invalid_input():
    client = create_app(model=ExampleModel()).test_client()
    assert client.post("/", data={"message": " "}).status_code == 400
    assert client.post("/", data={"message": "x" * 5001}).status_code == 400


def test_custom_threshold():
    client = create_app(model=ExampleModel(), threshold=0.95).test_client()
    response = client.post("/", data={"message": "example"})
    assert b"Likely legitimate" in response.data
    assert b"95.0%" in response.data


def test_example_and_threshold_display():
    client = create_app(model=ExampleModel(), threshold=0.95).test_client()
    assert b"95.0%" in client.get("/").data
    result = client.post("/", data={"example": "ordinary"})
    assert result.status_code == 200
    assert b"pick up some milk" in result.data
    assert b"Likely legitimate" in result.data
