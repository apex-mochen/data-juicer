# A zero-row native MinHash checkpoint produces a readable export

The public Ray executor runs the word-count filter before native BTS MinHash on the same 4,096 Parquet rows. The fixture contains 1,024 distinct documents, each repeated four times. Requiring two words removes every row. Requiring one word produces a nonempty control with an independently determined set of representatives.

Ray writes zero checkpoint files for an empty input. At `82cae6abbd5ec929ceb8fa034808a3a3d1e44cb1` the operator tries to open the missing checkpoint, and the CLI fails before export. At `4e25e39e359c0969bf50c7ca28d6842df1e70b52` the operator uses the completed Parquet write count to recognize a legitimate zero and the exporter writes readable Parquet metadata. A companion regression removes all or one of two real nonempty checkpoint partitions after a successful write. The operator raises in both cases and never returns an empty success in their place.

| Input | Before | After |
| --- | --- | --- |
| All rows removed by the filter | 3 of 3 fresh CLI sessions raised FileNotFoundError | 3 of 3 sessions completed and PyArrow reopened one valid file with zero rows |
| All rows reach MinHash | 1,024 retained in each of 3 sessions | 1,024 retained in each of 3 sessions |
| Healthy median wall time | 10.856 s | 10.403 s |

Healthy timing includes cluster startup, Parquet input, both operators, final export and Ray shutdown. All six healthy sessions matched the complete ordered records, including stats and metadata, as well as the ID/text/group oracle. The measured hardware and three repetitions describe this workload. The tested export target is a local filesystem. When Ray has inferred an Arrow schema on an empty dataset the output preserves its configured retained fields. When no schema is known the output is a zero-column, zero-row Parquet file.

The native tests also cover a strict upstream failure and an allowed upstream skip that leaves no rows. The native and exporter suite passed 11 local tests on Ray 2.52.0. The final regression additionally checks the case where exactly one of two committed partitions disappears.

## Reproduce

Use Windows Python 3.12.14 with Ray 2.52.0, PyArrow 26.0.1, pandas 2.3.3, NumPy 2.2.6 and the Data-Juicer CPU dependencies. Ensure each checkout has its native MinHash and tokenizer extensions built through the project's Cython build hook. Both revisions use identical native sources. Run from this evidence directory and supply the checkout paths. The replay generates the corpus locally and writes a fresh result directory.

```sh
python compare.py before after replay
```

[Per-session timings and checksums](results.json)
