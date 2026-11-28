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

## Try it with five fictional reports

In a second terminal in the same folder, run:

```bash
uv run --locked --no-dev python make_demo.py
```

1. Open **Classification**. Choose the files from the new `demo-workbooks/` folder:

   | Form field | Demo file | What it contains |
   | --- | --- | --- |
   | Classificator XLSX | `classificator.xlsx` | Allowed codes: `category`, `describing`, optional `note` |
   | Descriptions XLSX | `input.xlsx` | One report per row in `description` |
   | Expert examples XLSX (optional) | `expert.xlsx` | Past reports with a human-checked `code` and `description` |

2. Leave **Suggestion mode** on **Classic** and click **Start**. No AI key is needed. When the job finishes, download **Full result** to see the reason for each suggestion, or **Code result** for just the codes and descriptions.
3. To check your result, open **Generate → Check quality**. Use `expected.xlsx` as the answer key and your downloaded result as the prediction. Keep the rows in the same order. Don’t use the answer key as training examples.

For your own files, use the same columns. You can save a codebook and examples under **Settings → References** instead of uploading them every time.

## Choose a suggestion mode

| Mode | How it chooses |
| --- | --- |
| **Classic** | Searches for matching words and examples. It can suggest a best guess without AI. Start here and review the results. |
| **All candidates** | Sends the report and **every code and definition** to your chosen AI in one request per report. No examples or search filter. Choose a model that can read the whole book. |
| **Evidence pilot (18 or 24)** | Accepts a unique exact description match automatically. Otherwise it gives the AI a shorter list. Enable **FastEmbed (local)** to also find definitions and expert examples with similar meanings. |

In the last two modes, a row that needs an AI decision stays blank for review if AI is off, fails, or cannot choose. A suggested code is not a guarantee: check it before using it in an official report.

To connect a model, use the English or Russian guides in **Settings** and click **Test AI response**. **ChatGPT API** uses an API key; **Codex** uses a signed-in Codex CLI on the app server (not included in the Docker image). To use FastEmbed with uv, start the app with `uv run --locked --no-dev --extra embeddings python app.py`.

## Deploy with Docker instead

Use Docker Compose 2.24 or newer. If you already created `.env` with the setup command above, keep it. **Docker-only setup:** run `docker compose run --rm --build --no-deps app python setup_local.py --print-env` in a private terminal. Copy the three generated settings into a new `.env` in the project folder, keeping the quotes. On Linux or macOS, run `chmod 600 .env`.

```bash
docker compose up -d --build --wait  # start in the background
docker compose logs -f app          # view logs; Ctrl+C stops viewing them
docker compose down                 # stop the app when finished; keeps saved files
```

Open the same local address as above. Docker keeps saved files in a volume; **`docker compose down -v` deletes that volume**. For the demo with Docker, run `docker compose exec app python make_demo.py --output-dir /app/data/demo-workbooks`, then `docker compose cp app:/app/data/demo-workbooks ./demo-workbooks`.

## Keep work data private

- Keep `.env`, `data/`, workbooks, exports, and backups out of Git. A ZIP of your working folder can include them even when Git ignores them. Share a clean source checkout instead.
- A hosted chat provider receives report text and candidate information. **All candidates sends the entire codebook each time.** A hosted embedding provider also receives the texts it searches. Use only services approved for your data.
- The app is for a trusted operator, not a public upload site. It listens on your computer by default. For remote use, keep it behind an SSH tunnel or an HTTPS proxy. Do not expose the unauthenticated legacy panel.

**Other tools:** The **Generate** page can also create sample reports and clean example sheets. Developers can run `uv run --locked --extra embeddings pytest` for the tests. The optional REST API requires a private `API_TOKEN` except for its health check; set the token and restart before using it. See the [legacy guide](legacy/README.md) for the older tools and [LICENSE](LICENSE) for the license.
