# mlops-inference

[![CI](https://github.com/pa-sh0k/mlops-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/pa-sh0k/mlops-inference/actions/workflows/ci.yml)

Домашние задания по курсу MLOps, оба в одном репозитории:

- **ДЗ1** - сервис инференса по [Open Inference Protocol](https://github.com/kserve/open-inference-protocol) (KServe v2), Docker-образ и CI/CD с публикацией в GHCR;
- **ДЗ2** - этот же сервис в Kubernetes: манифесты в `k8s/`, параметры для проверяющей программы в `check.yaml`.

Модель распознает рукописные цифры (MNIST). REST работает всегда, gRPC включается отдельной
переменной окружения.

Коротко, что нужно для проверки:

```
образ    ghcr.io/pa-sh0k/mlops-inference:1.0.0  (linux/amd64 и linux/arm64)
порт     8080 (HTTP)
модель   mnist-mlp
вход     image, FP32, [1, 1, 28, 28]
выходы   probabilities, FP32, [1, 10]
         label, INT64, [1]
```

## Запуск

```bash
docker run --rm -p 8080:8080 ghcr.io/pa-sh0k/mlops-inference:1.0.0
```

В другом терминале:

```bash
# метаданные модели
curl http://localhost:8080/v2/models/mnist-mlp

# инференс; в примере настоящая семерка из MNIST, так что в ответе должен быть label = 7
curl -X POST http://localhost:8080/v2/models/mnist-mlp/infer \
  -H 'Content-Type: application/json' -d @examples/infer-request.json
```

Swagger открывается на <http://localhost:8080/docs>, сама схема лежит на `/openapi.json`.

## Модель

Веса взяты с Hugging Face: [`dacorvo/mnist-mlp`](https://huggingface.co/dacorvo/mnist-mlp)
(Apache-2.0). Это обычный перцептрон 784 -> 256 -> 256 -> 10. Ревизия и sha256 файла
зафиксированы в `Dockerfile`, так что образ всегда собирается с одними и теми же весами.

По условию в образе можно держать только fastapi, uvicorn, grpcio, onnx и safetensors, то есть
ни `torch`, ни `onnxruntime` взять нельзя. Поэтому сделано так: при старте сервис читает
`model.safetensors`, собирает из весов ONNX-граф и выполняет его через
`onnx.reference.ReferenceEvaluator` (под капотом это numpy). Для сети такого размера этого
хватает с большим запасом, см. отчет о нагрузке ниже.

Предобработка тоже зашита в граф: значения обрезаются до 0-255, делятся на 255 и нормируются
(среднее 0.1307, стандартное отклонение 0.3081). Обрезка нужна, чтобы ответ оставался конечным
при любых числах на входе, иначе на огромных значениях легко получить inf и NaN.

Точность на полной тестовой выборке MNIST - **96.57%** (9657 из 10 000). Данные брал из
[`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) (MIT), первые 20 картинок лежат в
`tests/data/mnist_samples.json` и используются в тестах. Замер можно повторить скриптом
`scripts/mnist_samples.py`.

## API

```
GET  /v2/health/live           {"live": true}, от модели не зависит
GET  /v2/health/ready          {"ready": true} или 503, пока модель не загружена
GET  /v2                       имя и версия сервера
GET  /v2/models                список моделей
GET  /v2/models/{name}         метаданные: версии, платформа, входы и выходы
GET  /v2/models/{name}/ready   готовность модели
POST /v2/models/{name}/infer   инференс
POST /v2/repository/index      состояние модели в формате model repository
```

Те же пути есть и с версией: `/v2/models/{name}/versions/{version}[/ready|/infer]`.

Сигнатура статическая, поэтому требования к запросу на инференс довольно строгие:

- в `inputs` ровно один тензор: `name` = `image`, `datatype` = `FP32`, `shape` = `[1, 1, 28, 28]`
  (начиная с 1.1.0 вместо него можно прислать `entity_id`, см. про базу признаков ниже);
- в `data` либо 784 числа подряд (по строкам), либо вложенные массивы ровно по `shape`;
- годится любое JSON-число, а вот строки, `true`/`false` и `null` на месте чисел отклоняются;
- через `outputs` можно запросить только часть выходов, `id` возвращается как есть;
- неизвестные поля игнорируются, тело запроса не больше 8 МиБ.

Любая ошибка приходит в виде `{"error": "<описание>"}`. Коды:

- 400 - невалидный JSON или тензор не по сигнатуре;
- 404 - нет такой модели, версии или пути;
- 405 - метод не поддерживается;
- 413 - слишком большое тело запроса;
- 503 - модель еще не загружена.

gRPC (`inference.GRPCInferenceService`, proto лежит в `proto/open_inference_grpc.proto`) по
умолчанию выключен и поднимается, если задать `GRPC_PORT`. Тензоры принимает и в типизированных
полях, и в "сыром" виде.

## Переменные окружения

| Переменная | По умолчанию | Зачем |
|---|---|---|
| `MODEL_NAME` | `mnist-mlp` | имя модели в путях и метаданных |
| `MODEL_PATH` | `/opt/model/model.safetensors` | файл весов; пока его нет, сервис не готов |
| `MODEL_VERSION` | версия образа | версия модели в метаданных |
| `HTTP_PORT` (или `PORT`) | `8080` | порт REST |
| `GRPC_PORT` | не задан | порт gRPC, без него gRPC выключен |
| `WORKERS` | `min(4, число CPU)` | число процессов |
| `MAX_BODY_BYTES` | `8388608` | лимит на размер тела запроса |
| `LOG_LEVEL` | `info` | уровень логирования |
| `ACCESS_LOG` | `false` | лог запросов |
| `FEATURE_DB_HOST` | не задан | адрес базы признаков; без него запросы по `entity_id` выключены |
| `FEATURE_DB_PORT` | `6379` | порт базы признаков |
| `FEATURE_DB_USERNAME`, `FEATURE_DB_PASSWORD` | не заданы | доступ к базе признаков |

## CI/CD

Пайплайн один, `.github/workflows/ci.yml`. Запускается на push в `main`, на теги `v*` и на
pull request'ы:

1. `test` - `ruff` и `pytest`;
2. `image` - собирает образ, поднимает контейнер и проверяет его скриптами `scripts/smoke.sh` и
   `scripts/fuzz.py`, потом смотрит на размер образа и сверяет SBOM (syft) со списком
   разрешенных пакетов;
3. `publish` - собирает образ под amd64 и arm64 и пушит в GHCR вместе с SBOM (только на push,
   на PR не запускается).

Релиз делается тегом: `vX.Y.Z` публикует образы `X.Y.Z`, `X.Y` и `latest`, а версия попадает в
метаданные сервиса. Push в `main` обновляет только тег `edge`.

Какие версии есть:

- `1.0.0` - сервис инференса, REST и gRPC (ДЗ1);
- `1.1.0` - добавлены запросы по `entity_id` через базу признаков, этот образ используется в `k8s/`;
- `1.2.0` - код тот же, версия нужна для проверки обновления и отката.

В образе только `fastapi`, `uvicorn`, `grpcio`, `onnx`, `safetensors` и их транзитивные
зависимости. Полный список - в `scripts/sbom-allowlist.txt`, версии с хешами - в `requirements.txt`.

## Нагрузочное тестирование

Отчет лежит в [docs/load-testing.md](docs/load-testing.md), сценарии k6 и сырые результаты - в
`loadtest/`. Если коротко: 7500 запросов в секунду в течение трех минут без единой ошибки, p99
около 2.3 мс (4 воркера).

## Kubernetes (ДЗ2)

Все манифесты лежат в `k8s/`, цифры в именах файлов задают порядок применения:

- `10-inference-config.yaml` - ConfigMap `inference-config`: имя модели, путь к весам, URL и
  sha256 файла, плюс пара ключей для проверяющей программы;
- `11-inference-db-secret.yaml` - Secret `inference-db` с логином и паролем базы признаков.
  **Значения тестовые**, настоящих секретов в репозитории нет;
- `20-inference-data-pvc.yaml` - PVC `inference-data` под файл модели;
- `30-model-download-job.yaml` - Job `model-download`: скачивает веса на том и сверяет sha256;
- `40-`, `41-`, `42-inference-db-*.yaml` - база признаков (Redis) с начальными данными и Service к ней;
- `50-inference-deployment.yaml` - Deployment `inference`: 2 реплики, пробы, requests и limits,
  том с моделью смонтирован только на чтение;
- `51-inference-service.yaml` - Service `inference` (ClusterIP, порт 8080);
- `60-inference-hpa.yaml` - HPA `inference`: от 2 до 3 реплик по CPU.

Локально все проверялось на kind. Нужны Docker, [kind](https://kind.sigs.k8s.io/) и `kubectl`.

```bash
# кластер mlops с metrics-server; скрипт переключает текущий контекст kubectl на kind-mlops
scripts/kind-up.sh

kubectl apply -f k8s/
kubectl rollout status deployment/inference --timeout=180s
```

Пока Job не скачал модель, поды запущены, но не Ready (`/v2/health/ready` отдает 503). Как только
файл появляется на томе, они подхватывают его сами, без рестарта.

Проверить руками:

```bash
kubectl port-forward svc/inference 8080:8080

# во втором терминале, в ответе должен быть label = 7
curl -X POST http://localhost:8080/v2/models/mnist-mlp/infer \
  -H 'Content-Type: application/json' -d @examples/infer-request.json
```

**ConfigMap.** `MODEL_NAME` и `MODEL_PATH` приходят из `inference-config`. Имя модели можно
поменять, после рестарта оно изменится и в метаданных, и в путях API:

```bash
kubectl patch configmap inference-config --type merge -p '{"data":{"MODEL_NAME":"digits"}}'
kubectl rollout restart deployment/inference
```

**Обновление и откат.** Версия образа видна в метаданных модели (поле `versions`) и в `GET /v2`,
так что по ним понятно, какая версия сейчас отвечает:

```bash
kubectl set image deployment/inference inference=ghcr.io/pa-sh0k/mlops-inference:1.2.0
kubectl rollout undo deployment/inference
```

**База признаков.** Если задан `FEATURE_DB_HOST`, вместо тензора можно прислать идентификатор
сущности (`entity_id`). Сервис читает из Redis ключ `features:<id>` (массив из 784 чисел) и
подает его на вход модели. Логин и пароль берутся из Secret `inference-db`.

```bash
curl -X POST http://localhost:8080/v2/models/mnist-mlp/infer \
  -H 'Content-Type: application/json' -d @examples/infer-entity-request.json

# сначала у сущности demo лежит семерка; после замены признаков тот же запрос вернет 3
kubectl exec deployment/inference-db -- redis-cli COPY features:digit-3 features:demo REPLACE
```

Неизвестная сущность - 404, база недоступна - 503, в базе лежит мусор - 500. Обычные запросы с
тензором от базы не зависят.

**HPA.** От 2 до 3 реплик, цель - 50% от запрошенных 50m CPU. Числа подбирал по замерам на двух
репликах: в простое под ест около 3m (5%), при 50 rps на весь сервис - около 35m (70%), при
100 rps - около 53m (106%). На локальном кластере при 100 rps третья реплика становилась Ready
через 31-32 с, а через 44-59 с после снятия нагрузки снова оставалось две (два прогона).

### Проверка

Своя проверка - `scripts/verify-k8s.sh`. Скрипт раскатывает `k8s/` во временный namespace и
проходит по всем пунктам задания: реплики, DNS и Service, смена имени модели, том и Job, пробы,
пересоздание пода, обновление и откат, база признаков, масштабирование 2 -> 3 -> 2 под
нагрузкой. Занимает 2-3 минуты, больше половины времени уходит на HPA.

```bash
scripts/verify-k8s.sh
```

Проверяющая программа курса (`hw2-check`) берет параметры из `check.yaml`:

- `transport`, `port` - `http` и порт Service `inference`;
- `request` - пример запроса, `examples/infer-request.json`;
- `container` - контейнер с моделью в Deployment `inference`;
- `updateImage` - второй образ для проверки обновления и отката;
- `hpa` - в манифестах есть HPA `inference`;
- `db` - проверка базы признаков: запрос, ключи Secret с учетными данными, команда, которая
  меняет признаки, и ожидаемый `label` до и после (7 и 3).

Запускать из корня репозитория. С `-manifests` программа сама применяет `k8s/` во временном
namespace текущего кластера, с `-no-upload` ничего не отправляет и не тратит попытку:

```bash
./hw2-check -manifests -no-upload
```

Локальный прогон в этом режиме дает 13 из 13. Ключи `UPDATE_IMAGE` и `db.json` в ConfigMap
нужны для режима без `-manifests`, когда программа проверяет уже развернутый сервис; локально
проверялся только режим с `-manifests`.

Удалить кластер:

```bash
kind delete cluster --name mlops
```

## Разработка

Нужны [uv](https://docs.astral.sh/uv/) и Docker.

```bash
make venv        # окружение
make lint test   # ruff + pytest

make build run   # собрать образ и запустить контейнер
make smoke fuzz  # во втором терминале: проверить запущенный контейнер
```

`scripts/fuzz.py` работает по тому же принципу, что описан в условии ДЗ1: сам узнает имя модели и
сигнатуру из API, шлет тысячи корректных, битых и параллельных запросов и падает с ошибкой при
любом нарушении контракта.

## Структура

```
src/oip_server/   сам сервис: конфиг, модель, валидация запросов, REST, gRPC
tests/            юнит-тесты, тесты API и property-based
scripts/          smoke-тест, фаззер, проверка SBOM, работа с MNIST, kind и проверка кластера
k8s/              манифесты
loadtest/         сценарии k6 и сырые результаты
examples/         примеры запросов
proto/            gRPC-протокол (файл из KServe)
docs/             отчет о нагрузочном тестировании
```
