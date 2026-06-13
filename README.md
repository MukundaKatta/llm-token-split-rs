# llm-token-split

A small, dependency-free Rust library for splitting long text into overlapping
chunks that fit inside an LLM context window.

It is aimed at RAG pipelines, agent workflows, and any task that needs to feed a
long document to a model in pieces while preserving context across chunk
boundaries via configurable overlap.

## Features

- Character-based chunking with a configurable maximum chunk size.
- Configurable overlap so adjacent chunks share trailing/leading context.
- Unicode-safe: chunks are split on `char` boundaries, never inside a multi-byte
  UTF-8 sequence.
- Returns rich `Chunk` metadata (`index`, `text`, `start_char`, `end_char`) or
  plain strings.
- Predict the number of chunks ahead of time with `chunk_count`.
- Zero dependencies.

## Installation

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
llm-token-split = "0.1"
```

## Usage

```rust
use llm_token_split::{TextSplitter, SplitOptions};

// Custom options.
let splitter = TextSplitter::new(SplitOptions { chunk_size: 100, overlap: 20 });
let chunks = splitter.split("a very long document ...");
for chunk in &chunks {
    println!("chunk {}: [{}..{}] {}", chunk.index, chunk.start_char, chunk.end_char, chunk.text);
}

// Or use sensible defaults (chunk_size = 512, overlap = 64).
let splitter = TextSplitter::with_defaults();

// Just the text, without metadata.
let texts: Vec<String> = splitter.split_texts("hello world");

// Predict how many chunks a given length will produce.
let n = splitter.chunk_count(10_000);
```

### API overview

| Item | Description |
| --- | --- |
| `SplitOptions { chunk_size, overlap }` | Controls maximum chars per chunk and the number of chars shared between adjacent chunks. Implements `Default`. |
| `TextSplitter::new(opts)` | Build a splitter from explicit options. |
| `TextSplitter::with_defaults()` | Build a splitter using `SplitOptions::default()`. |
| `split(text) -> Vec<Chunk>` | Split into chunks with full metadata. Empty input yields an empty vector. |
| `split_texts(text) -> Vec<String>` | Split and return only the chunk strings. |
| `chunk_count(text_len) -> usize` | Number of chunks a string of the given length would produce. |

When `overlap >= chunk_size` (a degenerate configuration), the splitter advances
by a single character per step to make forward progress.

## Building and testing

```sh
cargo build
cargo test
```

## Tech stack

- Language: Rust (edition 2021)
- Crate type: library, no external dependencies

## License

Licensed under the MIT license, as declared in `Cargo.toml`.
