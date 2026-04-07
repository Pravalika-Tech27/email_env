---
title: Email Classification Environment
emoji: 📧
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
---
# OpenEnv Email Classification

A minimal, real-world task OpenEnv environment for email classification. 

## Description
This environment presents the agent with a short email text (observation) and tasks it with returning a categorical label (action). 

- **Observation**: `{"email": "..."}` 
- **Action**: `{"label": "..."}`
- **Task Types**: `easy` (spam classification), `medium` (importance classification), `hard` (customer support classification).

## How to run

### Local Server Build
Ensure `uv` is installed, then:
```bash
uv run server
```
This runs the FastAPI environment locally at port `8000`.

### Validate
Ensure you have openenv installed (`pip install openenv`), then run:
```bash
openenv validate
```

### inference.py
After starting the server locally, you can run the inference script. The inference script uses the OpenAI SDK.
```bash
export OPENAI_API_KEY="your_api_key_here"
python inference.py
```
