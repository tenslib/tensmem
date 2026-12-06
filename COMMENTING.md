# Commenting standard

How tensmem's code is commented.

The people who maintain this code may never have read an `mmap` manual page or the CUDA programming guide.
Someone who knows Rust should be able to understand the code from its comments: what each piece is for, why it is
shaped the way it is, and which outside documents it follows. The compiler checks some of these rules (see "Lints" below). The rest is up to review.

## 1. Every file starts with a module header

Use a `//!` block at the top of each file:

```rust
//! # Memory-mapped files
//!
//! Maps a whole file into the address space, read-only, and presents it as a CPU [`Buffer`].
//!
//! ```text
//!   model file on disk --mmap--> MappedFile (read-only CPU Buffer)
//!                                   +-- CPU code reads tensors in place
//!                                   +-- GPU backend uploads slices to VRAM
//! ```
//!
//! ## Not done here
//!
//! Writing to files, and mapping part of a file.
```

The header says three things:

1. What the module is for, in plain English.
2. Where it sits in the data flow. Use a small ASCII diagram for the larger modules.
3. What it deliberately does **not** do, so readers don't go looking for it here.

## 2. Every public item has a doc comment

Use `///` doc comments that cover:

- **Purpose**: one sentence first; `cargo doc` uses it as the summary.
- **Units and invariants**: bytes, never elements; whether an offset is from the start of a buffer or of a file;
  alignment guarantees.
- **`# Errors`** for every function that returns `Result`: which errors and when.
- **`# Panics`** if the function can panic, and why that can only happen through a programming error.
- **`# Safety`** for every `unsafe fn`: what the caller must guarantee.
- **`# Examples`** where a short example makes the use clearer than prose.

Private items get comments when their purpose is not obvious from their name and the module header.

## 3. Outside sources are named

When code depends on what an operating system, a driver or another library promises (what `mmap` does when a file
shrinks, what the CUDA driver needs before it can copy from host memory), name the source in the comment: the
manual page, the driver's documentation, the upstream code pinned to a commit. State the fact itself as well: the
reader should not need the source to know what the code relies on.

## 4. Our own decisions are marked

When we choose between reasonable options, and no upstream source makes the choice, write it down:

```rust
// DECISION: the CPU allocator aligns to 64 bytes. That is one cache line on x86-64 and on most
// ARM cores, and it is enough for AVX-512 loads. We rejected page alignment (4096) for small
// buffers because it wastes memory on the many tiny allocations a KV cache makes.
```

Give the reason and the alternative we rejected. A later maintainer can then revisit the decision
knowing what was weighed.

## 5. Every `unsafe` block says why it is sound

```rust
// SAFETY: `ptr` came from `alloc` with this same `layout` (see `CpuAllocation::new_zeroed`), and `self`
// is being dropped, so nothing else can use the pointer afterwards.
unsafe { std::alloc::dealloc(ptr, layout) };
```

`unsafe` code is allowed only in the modules the crate's documentation lists ("Unsafe code"); a test keeps the list
and the modules' permissions the same. What those modules give the rest of the crate, and its users, is safe.

## 6. Tone

- Write in full sentences, for a reader who is new to the subject.
- Explain *why*. Don't repeat *what* the next line of code already says.
- Define a term the first time a file uses it (for example, "a *device* here means one pool of memory that a
  backend manages").
- Keep comments true. When you change the code, change the comment in the same commit.

## 7. ASCII only

Comments, documentation and Markdown files hold ASCII characters only.

- A diagram is drawn with `-`, `|`, `+`, `>` and `v`; an arrow is `->`.
- A product is `*`, a size `2048 x 2048`, a sum `sum`, a range `2-5`, a section of a document `section 10`.
- A character the code handles is written as Rust writes it in a literal, `\u{2581}`, or by its code point,
  U+2581.

Why: a character that looks like an ASCII one and is not (a minus sign, a curly quote, a fullwidth bar, a
non-breaking space) cannot be told from it by eye, cannot be typed or searched for by the next maintainer, and makes
code hosts warn that the file "contains ambiguous Unicode characters".

Not covered: string literals and test data, which hold what the program reads and writes, and text a licence
requires word for word.

`make check` enforces it (`ascii`): a non-ASCII byte after a comment marker on a line of source, or anywhere in a
Markdown file, fails.

## 8. Lints

`Cargo.toml` sets these, and `make check` enforces them:

| lint | level | why |
|---|---|---|
| `missing_docs` | deny | every public item is documented |
| `unsafe_op_in_unsafe_fn` | deny | each unsafe operation gets its own `unsafe` block and `SAFETY` comment |
| `clippy::undocumented_unsafe_blocks` | deny | rule 5 |
| `clippy::missing_safety_doc` | deny | rule 2, `# Safety` |
| `clippy::missing_errors_doc` | warn | rule 2, `# Errors` |
| `clippy::missing_panics_doc` | warn | rule 2, `# Panics` |

`make check` turns warnings into errors, so in practice all of them must be clean before a commit.
