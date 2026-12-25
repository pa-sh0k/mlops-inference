# mlops-inference

[![CI](https://github.com/pa-sh0k/mlops-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/pa-sh0k/mlops-inference/actions/workflows/ci.yml)

Сервис инференса, который распознаёт рукописные цифры и отвечает по протоколу
[Open Inference Protocol](https://github.com/kserve/open-inference-protocol) (KServe v2).
REST работает всегда, gRPC включается переменной окружения. Образ собирается и публикуется
в GitHub Container Registry через GitHub Actions.

| Что | Значение |
|---|---|
| Образ | `ghcr.io/pa-sh0k/mlops-inference:1.0.0` (linux/amd64, linux/arm64) |
| Порт | `8080` (HTTP) |
| Имя модели | `mnist-mlp` |
| Вход | `image`, `FP32`, `[1, 1, 28, 28]` |
| Выходы | `probabilities`, `FP32`, `[1, 10]` и `label`, `INT64`, `[1]` |

## Быстрый старт

```bash
docker run --rm -p 8080:8080 ghcr.io/pa-sh0k/mlops-inference:1.0.0
```

Метаданные модели:

```bash
curl http://localhost:8080/v2/models/mnist-mlp
```

Инференс (в примере настоящая цифра из MNIST, ожидаемый ответ: `label` = 7):

```bash
curl -X POST http://localhost:8080/v2/models/mnist-mlp/infer -H 'Content-Type: application/json' -d @examples/infer-request.json
```

Интерактивная документация открывается на <http://localhost:8080/docs>, схема лежит на
`/openapi.json`.

## Модель

[`dacorvo/mnist-mlp`](https://huggingface.co/dacorvo/mnist-mlp) с Hugging Face (лицензия
Apache-2.0): трёхслойный перцептрон, 784 → 256 → 256 → 10. Ревизия и sha256 файла весов
зафиксированы в `Dockerfile`.

При старте сервис читает `model.safetensors`, собирает из весов граф ONNX и выполняет его
эталонным исполнителем `onnx.reference.ReferenceEvaluator`. Поэтому образу не нужны ни
`torch`, ни `onnxruntime`. Предобработка входит в граф: значения обрезаются до 0–255,
делятся на 255 и нормируются (среднее 0.1307, отклонение 0.3081). Обрезка гарантирует
конечный ответ для любых чисел на входе.

Точность на всей тестовой выборке MNIST: **96.57 %** (9657 из 10 000). Выборка взята из
[`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) (лицензия MIT), первые 20 цифр
лежат в `tests/data/mnist_samples.json`. Повторить замер можно скриптом
`scripts/mnist_samples.py`.

## REST API

| Метод и путь | Ответ |
|---|---|
| `GET /v2/health/live` | `{"live": true}`, не зависит от модели |
| `GET /v2/health/ready` | `{"ready": true}` или 503, пока модель не загружена |
| `GET /v2` | имя и версия сервера |
| `GET /v2/models` | список моделей |
| `GET /v2/models/{name}` | метаданные: версии, платформа, входы и выходы |
| `GET /v2/models/{name}/ready` | готовность модели |
| `POST /v2/models/{name}/infer` | инференс |
| `POST /v2/repository/index` | состояние модели в формате model repository |

Пути модели существуют и с версией: `/v2/models/{name}/versions/{version}[/ready|/infer]`.

Правила для запроса на инференс:

- в `inputs` ровно один тензор: `name` = `image`, `datatype` = `FP32`, `shape` = `[1, 1, 28, 28]`;
- `data` содержит 784 числа подряд (построчно) или вложенные массивы точно по `shape`;
- подходит любое число JSON; строки, `true`/`false` и `null` вместо чисел отклоняются;
- `outputs` позволяет выбрать часть выходов, `id` возвращается в ответе как есть;
- неизвестные поля игнорируются, размер тела ограничен 8 МиБ.

Любая ошибка возвращается как `{"error": "<описание>"}`:

| Код | Причина |
|---|---|
| 400 | неверный JSON или тензор не соответствует сигнатуре |
| 404 | неизвестная модель, версия или путь |
| 405 | метод не поддерживается |
| 413 | слишком большое тело запроса |
| 503 | модель ещё не загружена |

gRPC-сервис `inference.GRPCInferenceService` (`proto/open_inference_grpc.proto`) запускается,
если задать `GRPC_PORT`. Он принимает тензоры и в типизированном, и в «сыром» виде.

## Настройка

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `MODEL_NAME` | `mnist-mlp` | имя модели в путях и метаданных |
| `MODEL_PATH` | `/opt/model/model.safetensors` | файл весов; пока его нет, сервис не готов |
| `MODEL_VERSION` | версия образа | версия модели в метаданных |
| `HTTP_PORT` (или `PORT`) | `8080` | порт REST |
| `GRPC_PORT` | не задан | порт gRPC; без него gRPC выключен |
| `WORKERS` | `min(4, число CPU)` | число процессов |
| `MAX_BODY_BYTES` | `8388608` | предельный размер тела запроса |
| `LOG_LEVEL` | `info` | уровень логирования |
| `ACCESS_LOG` | `false` | журнал запросов |

## CI/CD

`.github/workflows/ci.yml` запускается на каждый push в `main`, на теги `v*` и на pull request:

1. **test**: `ruff` и `pytest`;
2. **image**: сборка образа, проверка запущенного контейнера скриптами `scripts/smoke.sh` и
   `scripts/fuzz.py`, контроль размера, сверка SBOM (syft) со списком разрешённых пакетов;
3. **publish**: сборка под amd64 и arm64 и публикация в GHCR вместе с SBOM.

Тег `vX.Y.Z` публикует образы `X.Y.Z`, `X.Y` и `latest`, а версия попадает в метаданные
сервиса. Push в `main` обновляет тег `edge`.

В образе есть только `fastapi`, `uvicorn`, `grpcio`, `onnx`, `safetensors` и их зависимости.
Полный список лежит в `scripts/sbom-allowlist.txt`, версии и хеши в `requirements.txt`.

## Нагрузочное тестирование

Отчёт: [docs/load-testing.md](docs/load-testing.md).

## Разработка

Нужны [uv](https://docs.astral.sh/uv/) и Docker.

```bash
make venv
```

```bash
make lint test
```

Собрать и запустить образ, затем во втором терминале проверить его:

```bash
make build run
```

```bash
make smoke fuzz
```

`scripts/fuzz.py` сам узнаёт имя модели и сигнатуру из API, отправляет тысячи корректных,
испорченных и параллельных запросов и завершается с ошибкой при любом нарушении контракта.

## Структура

```
src/oip_server/   сервис: конфигурация, модель, проверка запросов, REST, gRPC
tests/            модульные, API- и property-based-тесты
scripts/          smoke-тест, фаззер, проверка SBOM, работа с MNIST
loadtest/         сценарии k6 и сырые результаты
examples/         пример запроса
proto/            описание gRPC-протокола
docs/             отчёт о нагрузочном тестировании
```

## Лицензия

Apache-2.0, см. [LICENSE](LICENSE).
