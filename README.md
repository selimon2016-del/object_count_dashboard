# Introduction 
TODO: Give a short introduction of your project. Let this section explain the objectives or the motivation behind this project. 

# Getting Started

1. Install Dependencies
```bash
uv sync
uv pip install -e . 
```

2. Ensure LakeFS is configured. 
    * You should have a ./lakectl.yaml in your user home directory. 
    * Otherwise, follow this Notion guide: https://www.notion.so/LakeFS-23ad846a80e080a28dead1a72a1c3665?v=23ad846a80e080fc9d1c000c5f2267f2&source=copy_link

3. Run the Streamlit App: 
```bash
uv run streamlit run main.py
```


# Contribute
Pull a branch, make your changes, ensure tests pass and linting complete (using `uv run ruff check .`). And then submit a PR. 