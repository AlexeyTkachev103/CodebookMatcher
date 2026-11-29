# CodebookMatcher

CodebookMatcher suggests codes for short inspection or maintenance reports in Excel. Give it **your codebook** (a list of codes and what they mean) and **a sheet of reports**. It returns a new workbook to review, without changing your input files.

For example, if your codebook defines `M02` as “Compressed air leak,” the app can suggest `M02` for “Air escaping at the hose coupling.” It helps a team that would otherwise look up a code by hand for every row. You can try it without an AI account or any company data.

## Start on your computer

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). From the project folder, run:

```bash
uv run --locked --no-dev python setup_local.py  # first time only: choose an admin password
uv run --locked --no-dev python app.py
```

Open **[127.0.0.1:5051](http://127.0.0.1:5051/)** and sign in as `admin`. Next time, run only the second command. Docker is optional.

### Set up AI and semantic search

AI helps choose a code for a report. Semantic search finds codes and examples with a similar meaning, even when the words are different. Both are optional.

1. **Connect AI.** Open **Settings → AI**. Choose a **Provider**, check the **Model ID**, and enter an **API key** if the provider needs one. For example, choose **ChatGPT API** and enter an OpenAI API key. Click **Test AI response**, then **Save AI settings** if the test passes.
2. **Turn on semantic search.** If you started the app with `uv`, stop it and run this command from the project folder instead. If you use Docker, skip the command: the image already includes FastEmbed.

   ```bash
   uv run --locked --no-dev --extra embeddings python app.py
   ```

   Open **Settings → Embedding search** and set **Embedding backend** to **FastEmbed (local)**. Keep the default model; no API key is needed. Click **Test embedding search**. The first test may take longer because FastEmbed downloads its model. Set **Enable embedding search** to **Enabled**, leave **Embedding extra candidates** above zero, and click **Save AI settings**.
3. **Use both.** In **Settings → Classification accuracy**, set **Suggestion mode** to either **Evidence pilot** option and click **Save AI settings**. Open **Classification**, add your codebook and reports, and click **Start**. Expert examples are optional.

### AI provider guide

In **Settings → AI**, choose a provider and copy the model ID from its catalog. For a hosted provider, paste an API key with access to that model, or enter the **name** of the server environment variable that holds the key. For **Local Ollama**, install the model in Ollama and enter a URL the app can reach. Choose **No AI** if you don't want to use a chat model.

**Test AI response** sends a fictional request. It doesn't save settings or check accuracy on your reports.

| Provider | Links |
| --- | --- |
| Local Ollama | [Download](https://ollama.com/download) · [Models](https://ollama.com/search) · [API docs](https://docs.ollama.com/api/chat) |
| Ollama Cloud | [API keys](https://ollama.com/settings/keys) · [Models](https://ollama.com/search?c=cloud) · [Cloud setup](https://docs.ollama.com/cloud) |
| ChatGPT API (OpenAI) | [API keys](https://platform.openai.com/api-keys) · [Models](https://developers.openai.com/api/docs/models) · [Codex model](https://developers.openai.com/api/docs/models/gpt-5.2-codex) · [API docs](https://developers.openai.com/api/reference/resources/responses/methods/create) |
| Claude API (Anthropic) | [API keys](https://platform.claude.com/settings/keys) · [Models](https://platform.claude.com/docs/en/about-claude/models/overview) · [API docs](https://platform.claude.com/docs/en/api/messages) |
| OpenRouter / API | [API keys](https://openrouter.ai/settings/keys) · [Models](https://openrouter.ai/models) · [API docs](https://openrouter.ai/docs/quickstart) |

**ChatGPT API or Codex?**

- Choose **ChatGPT API** to use GPT or Codex models through the OpenAI API. You need an API key, API billing, and access to the model. A ChatGPT subscription isn't an API key.
- Choose **Codex** to [sign in](https://developers.openai.com/codex/auth) with a ChatGPT account that has Codex access. Install [Codex CLI](https://developers.openai.com/codex/cli) on the machine running CodebookMatcher and run `codex -c 'cli_auth_credentials_store="file"' login` as the app's user. Add `CODEX_CLI_ENABLED=1` to `.env`, restart the app, and test before saving. The standard Docker image does not include Codex CLI.

For another service that supports Chat Completions, choose **Custom (OpenAI-compatible)**. Enter its base URL without `/chat/completions` and its model ID. Use HTTPS for hosted services.

| Custom chat provider | Base URL | Links |
| --- | --- | --- |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | [API keys](https://aistudio.google.com/apikey) · [Compatibility](https://ai.google.dev/gemini-api/docs/openai) |
| Groq | `https://api.groq.com/openai/v1` | [API keys](https://console.groq.com/keys) · [Compatibility](https://console.groq.com/docs/openai) |
| Mistral AI | `https://api.mistral.ai/v1` | [API keys](https://console.mistral.ai/api-keys) · [API docs](https://docs.mistral.ai/api/) |
| DeepSeek | `https://api.deepseek.com/v1` | [API keys](https://platform.deepseek.com/api_keys) · [API docs](https://api-docs.deepseek.com/) |
| Hugging Face Inference Providers | `https://router.huggingface.co/v1` | [Access tokens](https://huggingface.co/settings/tokens) · [API docs](https://huggingface.co/docs/inference-providers/tasks/chat-completion) |
| Local servers | Use your server's URL | [vLLM](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/) · [LM Studio](https://lmstudio.ai/docs/developer/openai-compat) |

### Semantic search provider guide

Semantic search adds matches to the keyword results. It needs an **embedding model**, which you set up separately from AI. In **Settings → Embedding search**, choose an **Embedding backend**:

| Provider | What to enter | Links |
| --- | --- | --- |
| FastEmbed (local) | Use the default model. No key needed. | [Setup](https://qdrant.github.io/fastembed/) · [Supported models](https://qdrant.github.io/fastembed/examples/Supported_Models/) · [Default model](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) |
| Ollama (local) | Run `ollama pull nomic-embed-text` on the Ollama host and enter its URL and model. | [Download](https://ollama.com/download) · [Embedding models](https://ollama.com/search?c=embedding) |
| OpenAI embeddings | The form fills in `https://api.openai.com/v1` and `text-embedding-3-small`. | [API keys](https://platform.openai.com/api-keys) · [Embedding docs](https://developers.openai.com/api/docs/guides/embeddings) |
| OpenRouter embeddings | The form fills in `https://openrouter.ai/api/v1` and `openai/text-embedding-3-small`. | [API keys](https://openrouter.ai/settings/keys) · [Embedding docs](https://openrouter.ai/docs/api/api-reference/embeddings/submit-an-embedding-request) |
| Custom: Voyage AI | `https://api.voyageai.com/v1` and your model ID | [API keys](https://dash.voyageai.com/api-keys) · [Embedding docs](https://docs.voyageai.com/docs/embeddings) |
| Custom: Jina AI | `https://api.jina.ai/v1` and your model ID | [Models and API keys](https://jina.ai/embeddings/) |

- For a compatible service without a preset, select **Custom (OpenAI-compatible)** and enter the base URL without `/embeddings` plus the exact model ID. For a hosted service, enter an **Embedding API key** or the name of its server environment variable. The app doesn't copy the key from your AI settings.
- If Ollama runs on the Docker host, use an address the container can reach, such as `http://host.docker.internal:11434`, not `127.0.0.1`.
- **Test embedding search** uses fictional text and doesn't save settings. A working connection doesn't guarantee a match: **Embedding min similarity** controls which matches appear. After testing, enable search, keep the extra candidates above zero, and save as shown above.
- In **Classification**, you can also add an optional Excel sheet with `code` and `description` columns, including examples generated by the app.

Hosted AI providers receive report and candidate text. Hosted embedding providers receive the report, codebook, and example text used in search. Use an approved service for sensitive data, or run the models locally.

<details>
<summary>Инструкция на русском</summary>

#### Как настроить ИИ и семантический поиск

ИИ помогает выбрать код для описания. Семантический поиск находит коды и примеры с похожим смыслом, даже если слова отличаются. Обе функции необязательны.

1. Откройте **Настройки → ИИ**. Выберите провайдера, например **ChatGPT API**, проверьте идентификатор модели и укажите ключ API, если он нужен. Нажмите **Проверить ответ ИИ**. Если проверка прошла успешно, нажмите **Сохранить настройки ИИ**.
2. Если вы запустили приложение через `uv`, остановите его и выполните команду ниже из папки проекта. Если вы используете Docker, пропустите команду: FastEmbed уже есть в образе.

   ```bash
   uv run --locked --no-dev --extra embeddings python app.py
   ```

   Откройте **Настройки → Семантический поиск**. Выберите **FastEmbed (локально)** и оставьте модель по умолчанию. Ключ API не нужен. Нажмите **Проверить семантический поиск**. Первый тест может занять больше времени: FastEmbed загрузит модель. Включите поиск, оставьте число дополнительных кандидатов больше нуля и нажмите **Сохранить настройки ИИ**.
3. Откройте **Настройки → Точность классификации**. В поле **Режим подбора кодов** выберите один из двух пилотных вариантов и нажмите **Сохранить настройки ИИ**. Откройте раздел **Классификация**, добавьте классификатор и описания и нажмите **Старт**. Экспертные примеры необязательны.

Режим применяется только к классификации. **Классический** режим работает и без ИИ. **Все кандидаты** отправляет ИИ весь классификатор без семантического поиска. В пилотных режимах единственное точное совпадение принимается автоматически, а для остальных строк ИИ выбирает из списка до 18 или 24 кодов. Семантический поиск через **FastEmbed (локально)** помогает составить этот список. Если ИИ не выбрал код, строка остаётся пустой для проверки во всех режимах, кроме классического.

Параметр **Описаний на запрос к ИИ** действует только в режиме **Все кандидаты**: **1**, **5**, **10** или **50** (по умолчанию **1**). Это ограничение на число описаний в запросе, а не на число кодов. При значении **50** приложение отправляет ваш классификатор целиком один раз на пакет. Например, 120 описаний обычно отправляются тремя запросами: **50, 50 и 20**. Так классификатор повторяется реже, что может сократить число входных токенов, но каждый запрос становится больше. Если сервис сообщает об ограничении размера, приложение делит пакет, не исключая коды.

#### Справка: провайдеры ИИ

Ссылки на модели, ключи и документацию — в [таблицах выше](#ai-provider-guide). Скопируйте точный идентификатор модели из каталога провайдера. Для облачного сервиса введите ключ API или **имя** переменной окружения, в которой он хранится. Для локальной Ollama установите модель в Ollama и укажите адрес, доступный приложению. Чтобы работать без чат-модели, выберите **Без ИИ**. Проверка отправляет вымышленный запрос и не сохраняет настройки.

- Для **ChatGPT API** нужен ключ OpenAI, доступ к модели и настроенная оплата API. Подписка ChatGPT не заменяет ключ. Чтобы войти через аккаунт ChatGPT с доступом к Codex, выберите **Codex**. Установите [Codex CLI](https://developers.openai.com/codex/cli) на машине с приложением и выполните `codex -c 'cli_auth_credentials_store="file"' login` от имени пользователя приложения. Добавьте `CODEX_CLI_ENABLED=1` в `.env`, перезапустите приложение и проверьте ответ ИИ. В стандартном образе Docker нет Codex CLI.
- Если сервис поддерживает Chat Completions, выберите **Свой провайдер (совместимый с OpenAI)**. Укажите базовый URL без `/chat/completions` и идентификатор модели. Для облачного сервиса используйте HTTPS.

#### Справка: семантический поиск

Семантический поиск дополняет поиск по словам. Для него нужна отдельная модель эмбеддингов. Адреса, модели и ссылки — в [таблице выше](#semantic-search-provider-guide).

- Для локальной Ollama выполните `ollama pull nomic-embed-text` на машине с Ollama. Если Ollama работает на хосте Docker, укажите адрес, доступный из контейнера, например `http://host.docker.internal:11434`, а не `127.0.0.1`.
- Для OpenAI и OpenRouter форма подставит URL и модель. Для другого совместимого сервиса выберите **Свой провайдер**, укажите базовый URL без `/embeddings` и точный идентификатор модели. Ключ эмбеддингов или имя переменной окружения укажите отдельно: ключ из настроек ИИ не подставляется.
- Проверка использует вымышленные описания и не сохраняет настройки. Даже если подключение работает, результаты зависят от порога сходства. После проверки включите поиск, оставьте число дополнительных кандидатов больше нуля и сохраните настройки. В разделе **Классификация** можно также добавить таблицу примеров с колонками `code` и `description`.

Облачные провайдеры ИИ получают описания и данные о кандидатах. Облачные сервисы эмбеддингов получают тексты описаний, классификатора и примеров, используемые для поиска. Для конфиденциальных данных используйте разрешённый сервис или запустите модели локально.

</details>

## Try it with five fictional reports

In a second terminal in the same folder, run:

```bash
uv run --locked --no-dev python make_demo.py
```

1. Open **Classification**. Choose the files from the new `demo-workbooks/` folder:

   | Form field                      | Demo file            | What it contains                                           |
   | ------------------------------- | -------------------- | ---------------------------------------------------------- |
   | Classificator XLSX              | `classificator.xlsx` | Allowed codes: `category`, `describing`, optional `note`   |
   | Descriptions XLSX               | `input.xlsx`         | One report per row in `description`                        |
   | Expert examples XLSX (optional) | `expert.xlsx`        | Past reports with a human-checked `code` and `description` |

2. Click **Start**. The default mode is **Classic**, so no AI key is needed. If you changed the mode before, select **Classic** in **Settings → Classification accuracy** and save. When the job finishes, download **Full result** to see the reason for each suggestion, or **Code result** for just the codes and descriptions.
3. To check your result, open **Generate → Check quality**. Use `expected.xlsx` as the answer key and your downloaded result as the prediction. Keep the rows in the same order. Don’t use the answer key as training examples.

For your own files, use the same columns. You can save a codebook and examples under **Settings → References** instead of uploading them every time.

## Choose a suggestion mode

Open **Settings → Classification accuracy**, choose a **Suggestion mode**, and click **Save AI settings**. The mode applies to future **Classification** runs only. Classification, Generate examples, Service data, and Check quality use the saved AI settings whenever they need AI.

| Mode | How it chooses |
| --- | --- |
| **Classic** (default) | Looks for matching words and examples. It can suggest a code without AI. Semantic search can add matches with similar meanings. |
| **All candidates** | Gives AI **every code and definition** for each report. It doesn't use expert examples or semantic search. Choose a model that can read the whole codebook. |
| **Evidence pilot — up to 18 codes** | Accepts a unique exact description match automatically. Otherwise AI chooses from a shortlist of up to 18 codes. |
| **Evidence pilot — up to 24 codes** | Works like the 18-code option but gives AI a longer shortlist. |

Both pilot options use only **FastEmbed (local)** for semantic search. It can add definitions and expert examples with similar meanings to the shortlist. In **All candidates** and both **Evidence pilot** options, a row that needs an AI decision stays blank for review if AI is off, fails, or cannot choose. Check suggested codes before using them in an official report.

### Batch reports in All candidates mode

Under **Settings → Classification accuracy**, set **Reports per AI request** to **1**, **5**, **10**, or **50**, then click **Save AI settings**. The default is **1**. This setting only affects **All candidates**.

The setting limits the number of reports per request, not the number of codes. The app sends **your full codebook once per batch** instead of repeating it for every report. At **50** reports per request, 120 reports normally take three requests: **50, 50, and 20**.

Larger batches repeat the codebook fewer times and can save input tokens, but each request is larger. Try **5** or **10** if **50** is too much for your model. If the provider reports a size limit, the app retries with smaller batches without dropping any codes. Missing or invalid answers stay blank for review.

## Deploy with Docker instead

Use Docker Compose 2.24 or newer. If you already created `.env` with the setup command above, keep it. **Docker-only setup:** run `docker compose run --rm --build --no-deps app python setup_local.py --print-env` in a private terminal. Copy the three generated settings into a new `.env` in the project folder, keeping the quotes. On Linux or macOS, run `chmod 600 .env`.

```bash
docker compose up -d --build --wait  # start in the background
docker compose logs -f app          # view logs; Ctrl+C stops viewing them
docker compose down                 # stop the app when finished; keeps saved files
```

Open the same local address as above. Docker keeps saved files in a volume; **`docker compose down -v` deletes that volume**. For the demo with Docker, run `docker compose exec app python make_demo.py --output-dir /app/data/demo-workbooks`, then `docker compose cp app:/app/data/demo-workbooks ./demo-workbooks`.
