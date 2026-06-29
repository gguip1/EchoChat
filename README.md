# EchoChat

EchoChat is a local KakaoTalk style-validation spike. It parses a 1:1 KakaoTalk export, builds `me -> target` turn pairs, extracts a compact style profile, retrieves similar examples, and generates an HTML replay report with local or API-backed LLM providers.

The current maintained path is the spike CLI in `scripts/spike.py`. The older Streamlit/demo files are legacy.

## Install

```bash
pip install -r requirements.txt
```

## Quick Start

For the checked-in sample fixture:

```bash
python scripts/chat.py --file tests/fixtures/kakao_sample_ko.txt --me "Me" --target "Friend"
```

For a real KakaoTalk export:

```powershell
python scripts/chat.py `
  --file "data\KakaoTalk_20260524_0106_02_524_이강민.txt" `
  --me "기용" `
  --target "이강민"
```

If your environment's `pip.exe` launcher is broken, use the venv Python directly:

```powershell
.\.venv\Scripts\python.exe scripts/chat.py `
  --file "data\KakaoTalk_20260524_0106_02_524_이강민.txt" `
  --me "기용" `
  --target "이강민" `
  --debug
```

`--debug` prints the selected provider/model, retrieval confidence, examples, prompt size, raw reply, and quality flags. Use `--debug-prompt` only when you also need to inspect the full prompt.

## LLM Providers

EchoChat selects the LLM provider with `LLM_PROVIDER`.

- `ollama`: default provider
- `upstage`: Upstage Chat API provider

If `LLM_PROVIDER` is not set, EchoChat uses Ollama.

### Ollama

Install Ollama and pull the models you want to compare:

```bash
ollama pull qwen3.5:9b
ollama pull gemma4:e4b
```

PowerShell:

```powershell
$env:LLM_PROVIDER="ollama"
```

Run:

```bash
python scripts/spike.py --file tests/fixtures/kakao_sample_ko.txt --me "Me" --target "Friend" --sample-size 3
```

You can override model names:

```bash
python scripts/spike.py --file chat.txt --me "Me" --target "Friend" --models qwen3.5:9b gemma4:e4b
```

### Upstage

Create an API key in Upstage Console, then set environment variables. The provider uses `https://api.upstage.ai/v1` as the API base URL.

PowerShell:

```powershell
$env:LLM_PROVIDER="upstage"
$env:UPSTAGE_API_KEY="your_api_key"
$env:UPSTAGE_MODEL="solar-mini"
```

`UPSTAGE_MODEL` is optional. If it is not set, EchoChat uses `solar-pro3`.

Run:

```bash
python scripts/spike.py --file tests/fixtures/kakao_sample_ko.txt --me "Me" --target "Friend" --sample-size 3
```

When `LLM_PROVIDER=upstage` and `--models` is omitted, the spike uses `UPSTAGE_MODEL` as the single comparison model. If you pass `--models`, those names are used as the model list.

Do not commit API keys. `.env` is ignored by git, and API keys are not printed in errors or reports.

## Chat CLI

Use `scripts/chat.py` when you want to actually chat in the terminal. It uses the same parser, style profile, retriever, prompt builder, and selected LLM provider as the spike, but it does not generate a replay report.

```bash
python scripts/chat.py --file chat.txt --me "Me" --target "Friend"
```

With the sample fixture:

```bash
python scripts/chat.py --file tests/fixtures/kakao_sample_ko.txt --me "Me" --target "Friend"
```

The CLI reads `LLM_PROVIDER`, `UPSTAGE_API_KEY`, and `UPSTAGE_MODEL` from the environment or `.env`. Use `--model` to override the provider default for one chat session:

```bash
python scripts/chat.py --file chat.txt --me "Me" --target "Friend" --model solar-mini
```

Enter an empty line or press `Ctrl+C` to stop.

## Output

The spike writes an HTML report under `reports/` by default:

```text
reports/run-YYYYMMDD-HHMM.html
```

Use `--output` to choose a path:

```bash
python scripts/spike.py --file chat.txt --me "Me" --target "Friend" --output reports/my-run.html
```

## Project Structure

- `echochat/kakao_parser.py`: KakaoTalk export parsing and filtering
- `echochat/turns.py`: 1:1 turn-pair construction
- `echochat/features/`: style profile extraction
- `echochat/retrieval/`: TF-IDF example retrieval
- `echochat/generation/`: prompt building, providers, and quality checks
- `echochat/evaluation/`: replay and HTML report rendering
- `scripts/chat.py`: terminal chat CLI
- `scripts/spike.py`: local CLI orchestration
