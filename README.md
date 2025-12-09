# Chatbot Tool

### Create Virtual ENV and Activate

```
python -m venv .venv
source ./.venv/Script/activate
```

### Installation

```
pip install -r requirements.txt
```

### First Training

```
python index_markdown_to_chroma.py
```

### Run api server

```
uvicorn api:app --reload --port 8000
```

### Open Browser

```
http://localhost:8000/docs
```

Notes[https://github.com/WADComs/WADComs.github.io/]
