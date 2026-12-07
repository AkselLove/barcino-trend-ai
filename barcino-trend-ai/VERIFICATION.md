# Technical verification — 7 December 2026

## Observed results

- Environment: Linux, Python 3.12.16. Direct dependency versions are in requirements.txt.
- Executed command: `.venv/bin/python -m pytest -q tests`
- Observed result: **20 passed**.
- Python compilation: successful.
- Local Streamlit HTTP health probe: **200 ok**. The server was started for the check and then stopped.
- Streamlit AppTest: app starts without an API key, loads 15 starter sources, records no invented answers or evaluations, and disables the generation/index action. Source selection and restoration were exercised.
- RAG unit tests: FAISS indexing/retrieval, source metadata, text extraction limits, source-change fingerprint, known and fabricated citations, exact evidence excerpts, independent grounding rejection, abstention, incomplete-response failure, token/cost arithmetic, question bounds and test-register counts.
- Network/model calls in unit tests use deterministic fake fixtures. They do NOT establish that an actual LLM will answer correctly or abstain reliably.

## Not executed / not established

- No live OpenAI embedding or generation request: no user API key was supplied.
- Ten designer questions and five failure probes are prepared but **0 have been run against the live model**. There is no measured success rate or observed hallucination example.
- No measured cost per real question. The UI contains dated reference prices and clearly labelled illustrative arithmetic, then logs usage when real calls complete.
- No Streamlit Community Cloud deployment or public URL. GitHub/Cloud account access and secrets must be configured by the account owner.
- Windows and macOS launchers were supplied but not executed on those operating systems.
- The 15-source library contains short AI-assisted paraphrased reading notes, not full original articles. The team must read/check original publications and can replace these notes with permitted full-text files.

## Before recording the demonstration

1. Configure your own API key in Streamlit secrets, verify model availability and build the index.
2. Ask one specific season/year question and inspect each source and quote.
3. Run all ten designer tests and five failure probes; rate manually and export evidence.
4. If a probe abstains, record abstention. If it hallucinates, preserve the actual output and explain the limitation. Never invent a failure or a success.
5. Save measured tokens, cost estimates and source collection with your test results.
6. If publishing, verify the real public URL and its access controls from a separate session.
7. Complete your own AI declaration and written report under the university rules.

## Technical references

Checked 7 December 2026:

- OpenAI model documentation and reference rates: https://developers.openai.com/api/docs/models/gpt-6-luna
- Embedding model: https://developers.openai.com/api/docs/models/text-embedding-3-small
- Structured outputs (schema conformance does not guarantee factual correctness): https://developers.openai.com/api/docs/guides/structured-outputs
- Streamlit deployment: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app
- Streamlit secrets: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management
