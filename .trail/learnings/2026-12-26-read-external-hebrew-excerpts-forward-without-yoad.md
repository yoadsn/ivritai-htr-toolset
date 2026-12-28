---
title: Read external Hebrew excerpts forward without splicing sources
author: Yoad
date: 2026-12-26
branch: main
id: l-f2619722
scope: repo
status: active
src: agent
touches:
  - document_synth/README.md
  - document_synth/gcp_gen/entrypoint.py
  - document_synth/htr_lines.py
  - document_synth/test_htr_lines.py
---

## Decided
- Choose the external file before choosing the start line so a large file does not crowd out smaller sources. Reflow adjacent lines from that position, ending the excerpt at a blank line, unsupported token, or end of file so training retains genuine word order and does not join unrelated fragments.
- When external files are supplied, use them in place of the default training mix and suppress automatic synthetic ID insertion. Otherwise some labels would stop being actual excerpts, defeating the purpose for semantic training. Keep held-out text configuration independent of the training CLI inputs.

## In the code
- `document_synth/htr_lines.py` shares the ordered external sampler across the local and sharded exporters. `document_synth/gcp_gen/entrypoint.py` accepts the same repeatable local-file flag for files accessible to the job.
