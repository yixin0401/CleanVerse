# CleanVerse

Official implementation of the paper **CleanVerse: Versatile Data Cleaning via Adaptive Planning and Multi-Agent Execution**.

[Supplementary Material (PDF)](supplementary.pdf)

CleanVerse is a versatile multi-agent framework that progressively instantiates a cleaning method through adaptive planning. It consists of Decomposer, Planner, and Executor Agents, which collaboratively translate a natural language request into structured requirements, construct an execution plan represented as a directed acyclic graph (DAG), and execute each node in a separate workspace.

As planning and execution alternate, CleanVerse progressively refines its cleaning strategy based on data characteristics revealed by intermediate results, narrowing the feasible method space until it instantiates a cleaning method that satisfies the user request.

To process data at scale, CleanVerse employs generated code for efficient batch processing and adopts decision models that directly predict a probability distribution over candidate answers for sample-level semantic judgments

![CleanVerse decomposes a cleaning request, adapts the task graph, and executes each node using generated code and semantic judgments.](assets/framework.png)

## Installation

### Backend

The reference environment uses Python 3.12 and Git.

```bash
git clone https://github.com/yixin0401/CleanVerse.git
cd CleanVerse
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Visualization Frontend (Optional)

Building the dashboard requires Node.js 22.12 or later and npm. The Python preview server hosts the compiled frontend.

```bash
cd frontend
npm ci
npm run build
cd ..
```

## Configuration

CleanVerse reads model settings, the task specification, and the workspace location from `config.yaml` by default. A [configuration template](config.example.yaml) is included in the repository.

```bash
cp config.example.yaml config.yaml
```

### Model Configuration

CleanVerse requires two model services:

- **Backbone LLM** — Handles request decomposition, adaptive planning, and task execution through an OpenAI-compatible Chat Completions API.
- **Decision model** — Provides sample-level semantic judgments through a JEV-compatible API.

The top-level `base_url`, `model`, and `api_key` fields configure the backbone LLM. The corresponding fields under `system_one` configure the decision model. `system_one.max_workers` limits the number of concurrent judgment requests.

### Task Configuration

The `system.request` field expresses the cleaning task in natural language. It can specify the optimization objective, execution budget, processing strategy, and sample selection criteria.

```yaml
system:
  metadata: data/metadata.csv
  manifest: data/dataset.yaml
  encoding: utf-8-sig
  request: |
    Identify and repair erroneous values in the movie table.
    Evaluate candidate repairs on dev_set.csv using cell-level repair F1.
    Refine the strategy for at most five iterations, then apply the
    best-performing strategy to the full table and save it as cleaned.csv.
  turn_reminder_threshold: 5
  max_merge_retries: 2

workspace:
  root: runs
```

CleanVerse resolves relative paths in `system.metadata`, `system.manifest`, and `workspace.root` from the directory containing the configuration file.

## Data Specification

CleanVerse represents a dataset with a CSV metadata file (`system.metadata`) and a YAML schema (`system.manifest`). The schema defines how to interpret and load each field and can also specify task-level attachments.

```text
data/
├── metadata.csv
├── dataset.yaml
└── references/
    └── dev_set.csv
```

### Metadata and Schema

Each CSV row represents one sample. Column names must be unique and match the keys under `columns` in the YAML schema. CleanVerse reserves `id` for automatically generated sample identifiers.

```yaml
columns:
  title:
    type: string
    description: Movie title.
  duration:
    type: string
    description: Running time in the original source format.
  rating:
    type: string
    description: Audience rating as recorded in the source table.
```

### Field Types

CleanVerse loads each field on demand and maps empty cells to `None`.

| Type | Loaded value |
| --- | --- |
| `string` | Original text of a nonempty cell |
| `int` | Integer |
| `float` | Finite floating-point number |
| `bool` | Boolean value |
| `image` | Pillow image loaded from the path in the CSV cell |
| `image_base64` | Base64-encoded image bytes and their MIME type |

Both image loaders resolve relative paths from the CSV directory. The optional `options.root` setting specifies the image directory.

### Attachments

The optional `attachments` list is a top-level entry in the YAML schema, alongside `columns`. It declares auxiliary files such as reference tables, development sets, and evaluation scripts.

```yaml
attachments:
  - path: references/dev_set.csv
    target: dev_set.csv
    description: Annotated movie records with reference values for evaluating cell repairs.
```

- `path`: Source file path, relative to the directory containing the YAML schema.
- `target`: Unique destination path within the task repository.
- `description` (optional): Description of how the agents should use the file.

CleanVerse copies attachments into the task repository before creating node worktrees. Changes to these copies do not affect the original files.

## Usage

### Run

By default, CleanVerse reads `config.yaml` from the repository root. The `--config` option selects a different configuration file.

```bash
python main.py
python main.py --config path/to/config.yaml
```

### Visualization

The `--preview` option opens a dashboard that tracks changes to the task graph, node states, and agent interactions during execution.

```bash
python main.py --preview
```

The standalone preview server displays traces from previous runs without starting a new workflow.

```bash
python -m preview.server
```

### Outputs

CleanVerse creates a separate directory for each run under `workspace.root` (default: `runs/`).

```text
runs/<task_id>/
├── repo/          # Task repository and initial attachments
├── worktrees/     # Node-specific files and artifacts
├── logs/          # Agent interaction traces
├── dags.jsonl     # Task graph snapshots
├── patchs.jsonl   # Incremental plan revisions
└── usage.json     # Model usage statistics
```

Each node runs in a separate Git worktree and inherits artifacts from its predecessors.

## License

The source code is released under the [MIT License](LICENSE).
