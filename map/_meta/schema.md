# System Map Schema - closed node types and rules

Closed node types under `map/`: `object` and `process`. All filenames use `kebab-case.md`.

## Frontmatter fields

### `object` (`map/objects/<cluster>/<name>.md`)
- `type: object`
- `cluster`: `runtime` | `engines` | `configs`
- `universe`: `live` | `leftover` | `ghost`
- `status`: `stub` | `verified` | `stale` (`verified` requires `verified_date`, `verified_ref`, and `path:line` citations)
- `verified_date`: `YYYY-MM-DD`
- `verified_ref`: git commit SHA or branch
- `entity`: relative path to owning source file(s)
- `description`: one-line summary (rendered by `_tools/index.py`)

Required sections: One sentence · Why this shape · Shape (with citations) · Connected to (`owns`, `owned-by`, `joins`, `looks-like-but-is-not`) · If you change this (`Hits`, `Does not hit` — first-order only) · Surfaces · See.

### `process` (`map/processes/<name>.md`)
- `type: process`
- `status`: `stub` | `verified` | `stale`
- `consumes`: list of relative `.md` links to object cards
- `produces`: list of relative `.md` links to object cards
- `description`: one-line summary (rendered by `_tools/index.py`)

Required sections: One sentence · Input → Movement → Output · Why this shape · Steps (with citations) · If you change this (`Hits`, `Does not hit`) · Surfaces · See.
