# Legacy workflows

This is the original `code-classificator` control panel and the scripts it launches. It retains the checkpoint, final picker, secondary verification model, sample generator, end-to-end benchmark pipeline, and side-by-side comparison of completed runs. It is separate from the primary application and does not share that app’s settings or database.

## Run with uv

From the repository root, generate fictional workbooks and start the legacy panel:

```bash
uv run --locked --no-dev python make_demo.py --output-dir legacy/demo-workbooks
uv run --locked --no-dev python legacy/webapp/app.py
```

Open [http://127.0.0.1:5001](http://127.0.0.1:5001/). This is a local-only tool without user authentication. Do not expose it through a reverse proxy or Docker port. Settings, jobs, logs, and outputs are saved under `legacy/webapp/data/`, which Git ignores.

In **Settings**, choose `demo-workbooks/classificator.xlsx` and optionally use `demo-workbooks/expert.xlsx` for training memory. In **Classificator**, run checkpoint suggestions on `demo-workbooks/input.xlsx`, then use the generated JSON in the final picker. Set an Ollama or API model for final selection. For API keys, set the named environment variable or add it to an ignored `legacy/.env` file. Use **Test** with the fictional `demo-workbooks/expected.xlsx` answer key.

## Run the scripts directly

```bash
uv run --locked --no-dev python legacy/suggest_codes.py \
  --input legacy/demo-workbooks/input.xlsx \
  --classificator legacy/demo-workbooks/classificator.xlsx \
  --output legacy/demo-workbooks/suggest.json

uv run --locked --no-dev python legacy/pick_code_ollama.py \
  --input legacy/demo-workbooks/input.xlsx \
  --classificator legacy/demo-workbooks/classificator.xlsx \
  --suggest legacy/demo-workbooks/suggest.json \
  --training-xlsx legacy/demo-workbooks/expert.xlsx \
  --provider ollama --model qwen3.5:4b --change-verify-model qwen3.5:4b \
  --output legacy/demo-workbooks/picked.json
```

`legacy/data_generator.py --help`, `legacy/suggest_codes.py --help`, and `legacy/pick_code_ollama.py --help` list the original advanced options. Real training files, report datasets, and the old private benchmark reports are not distributed here.
