PYTHON ?= .venv/bin/python
IMAGE ?= mlops-inference:dev
VERSION ?= 0.0.0-dev
URL ?= http://localhost:8080
PLATFORM ?=

MODEL_URL := https://huggingface.co/dacorvo/mnist-mlp/resolve/7ed1e96d182395fd7380ea8495b9eb2364ce9dc1/model.safetensors
MODEL_SHA256 := 59dfd2968fc0c60192c8e41ecff29f9271ec625684c9c3368ceae4166d089aec
LOCAL_MODEL := model/model.safetensors

.PHONY: venv lock proto lint format test model serve build run smoke fuzz

venv:
	uv venv --python 3.12
	uv pip install -r requirements.txt -r requirements-dev.txt

# Re-resolve pins: hash-locked runtime closure (identical for amd64 and arm64),
# dev tools constrained to it, and the SBOM allow-list derived from the runtime closure.
lock:
	uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
		--only-binary :all: --generate-hashes requirements.in -o requirements.txt
	uv pip compile --python-version 3.12 requirements-dev.in -o requirements-dev.txt
	sed -n 's/^\([A-Za-z0-9._-]*\)==.*/\1/p' requirements.txt > scripts/sbom-allowlist.txt

# Regenerate the committed gRPC stubs from the vendored protocol definition.
proto:
	$(PYTHON) -m grpc_tools.protoc -I proto --python_out=src/oip_server/pb \
		--grpc_python_out=src/oip_server/pb proto/open_inference_grpc.proto
	sed -i.bak 's/^import open_inference_grpc_pb2/from . import open_inference_grpc_pb2/' \
		src/oip_server/pb/open_inference_grpc_pb2_grpc.py
	rm src/oip_server/pb/*.bak

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

test:
	$(PYTHON) -m pytest

$(LOCAL_MODEL):
	PYTHONPATH=src $(PYTHON) -m oip_server.fetch --url $(MODEL_URL) --sha256 $(MODEL_SHA256) --dest $@

model: $(LOCAL_MODEL)

# Run the server from the source tree (no Docker).
serve: $(LOCAL_MODEL)
	PYTHONPATH=src MODEL_PATH=$(LOCAL_MODEL) $(PYTHON) -m oip_server

build:
	docker buildx build $(if $(PLATFORM),--platform $(PLATFORM)) --build-arg VERSION=$(VERSION) \
		-t $(IMAGE) --load .

run:
	docker run --rm -p 8080:8080 $(IMAGE)

smoke:
	scripts/smoke.sh $(URL)

fuzz:
	$(PYTHON) scripts/fuzz.py --url $(URL)
