---
name: find-verify-papers
description: Find relevant papers, download them into ref/ and cross-check the arXiv id against the title before citing.
triggers: paper, arXiv, ref, citation, literature, survey
---
# Find and verify papers

1. Search with a paper search tool or WebSearch. Prefer surveys and the original paper of a method.
2. Download the arXiv PDF into `ref/` named `<group>_<name>_<arXiv id>.pdf` (groups 01 to 07, see `ref/README.md`; network-quality and hyperparameter estimation algorithms go into `ref/optimazeDL/`, with prefixes `zc_`, `wq_`, `hp_`, `bm_`).
3. **Cross-check the title on the first page of the PDF against the arXiv id** (id 2008.11300 was once mistaken; the correct one is 2008.05441). If wrong, delete and download again.
4. Add a row to the `ref/README.md` table if it is a new group, and to "References" in `agent.md`.
5. Official code: pin the commit (`git ls-remote`), copy into `ref/optimazeDL/official_code/` only if the license allows; record it in `OFFICIAL_CODE.md`.
6. When describing a paper's ideas, state only what has been read. Anything from memory is marked "not cross-checked".
