# V2 public-source fetch protocol

`fetch_v2_sources.py` is the only source acquisition entry point for the v2
allocation. It is hard-bound to v2 manifest artifact SHA256
`4303f948aa26b268c85ccf49747d1e964e6dee7348c146b1643052912124c5e1`.
The default `added` plan contains exactly the 100 newly allocated FIT/DEV tasks
and has row-plan SHA256
`2b1a9db969b080ca5e947f72555c57513c8a0cf01d60b8d35e1ddc939e1a0146`.
No TEST or reserve row is selectable. `--scope all` expands only to the 160
total FIT/DEV rows.

Planning is network-free and does not create the cache:

```bash
agentic_grounding_plan/pilot/.venv/bin/python \
  agentic_grounding_plan/live_agentic_v1/fetch_v2_sources.py
```

After explicit network approval, fetch the added calibration rows with:

```bash
agentic_grounding_plan/pilot/.venv/bin/python \
  agentic_grounding_plan/live_agentic_v1/fetch_v2_sources.py \
  --fetch --workers 4
```

The fetcher accepts only the exact manifest URL of the form
`https://codeload.github.com/<owner>/<repo>/tar.gz/<40-hex-base-commit>`.
It rejects redirects away from that exact pinned URL, queries, fragments,
branches, alternate hosts, noncanonical tar paths, path traversal, escaping
links, device/FIFO entries, duplicate members, oversized archives, and
oversized extraction payloads. Extraction is implemented explicitly; it never
calls `extractall`.

The cache stays beside the study code at `source_cache_v2/`. Archives and
sources are deduplicated by repository/base commit. Every task receives a
relocatable JSON receipt binding the sealed manifest, complete manifest row,
URL/base commit, archive SHA256/size, deterministic source-tree SHA256, and
fetcher SHA256. A rerun validates those artifacts and skips completed groups.
Interrupted downloads retain a `.part` file and request the remaining byte
range. Existing but invalid receipts or unreceipted extracted trees cause a
hard failure; the fetcher never silently trusts or overwrites them.

Source acquisition is not environment qualification. After fetching, each
task still needs the separately frozen runtime, protected base/gold repair,
and actor-sandbox preflight before it can become evidence-eligible.
