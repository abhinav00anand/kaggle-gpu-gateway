# Contributing

Thanks for your interest in improving **Kaggle GPU Gateway**!

## Development Setup

```bash
git clone https://github.com/abhinav00anand/kaggle-gpu-gateway.git
cd kaggle-gpu-gateway
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest -v
```

Make sure all tests pass before opening a pull request. New endpoints or worker behaviors should include focused unit or integration tests in `tests/`.

## Pull Request Guidelines

- Keep changes small, focused, and easy to review.
- Never commit `.env`, `kaggle.json`, API tokens, or generated `worker_kernel/` directories.
- Follow existing code style: type annotations, Pydantic schemas, clear docstrings, and minimal dependencies.
- Update `README.md` or `.env.example` if you add or change environment variables or API fields.
