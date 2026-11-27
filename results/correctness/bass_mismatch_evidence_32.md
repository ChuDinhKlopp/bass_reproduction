# BASS 32-prompt first-mismatch evidence

| Case | BS | Row | Method | Index | Round:slot | Prefix | Geometry | Cache vs AR max | Attention max rel-L2 | Gap (BF16 ULP) | Classification |
|---:|---:|---:|---|---:|---|---|---|---:|---:|---:|---|
| 0 | 1 | 0 | PAD | 14 | 4:2 | yes | yes | 0.25 | 0.0023036 | 1.000 | near_tie_numerical_candidate |
| 0 | 1 | 0 | SPLIT | 14 | 4:2 | yes | yes | 0.25 | 0.0023036 | 1.000 | near_tie_numerical_candidate |
| 1 | 1 | 0 | PAD | 21 | 5:0 | yes | yes | 0.25 | 0.00182723 | 1.000 | near_tie_numerical_candidate |
| 1 | 1 | 0 | SPLIT | 21 | 5:0 | yes | yes | 0.25 | 0.00182723 | 1.000 | near_tie_numerical_candidate |
| 2 | 1 | 0 | PAD | 22 | 7:0 | yes | yes | 0.25 | 0.00198776 | 1.000 | near_tie_numerical_candidate |
| 2 | 1 | 0 | SPLIT | 22 | 7:0 | yes | yes | 0.25 | 0.00198776 | 1.000 | near_tie_numerical_candidate |
| 4 | 1 | 0 | PAD | 74 | 26:3 | yes | yes | 0.25 | 0.00214328 | 1.000 | near_tie_numerical_candidate |
| 4 | 1 | 0 | SPLIT | 74 | 26:3 | yes | yes | 0.25 | 0.00214328 | 1.000 | near_tie_numerical_candidate |
| 5 | 1 | 0 | PAD | 65 | 23:0 | yes | yes | 0.25 | 0.00197073 | 1.000 | near_tie_numerical_candidate |
| 5 | 1 | 0 | SPLIT | 65 | 23:0 | yes | yes | 0.25 | 0.00197073 | 1.000 | near_tie_numerical_candidate |
| 7 | 1 | 0 | PAD | 31 | 8:0 | yes | yes | 0.25 | 0.00193441 | 2.000 | near_tie_numerical_candidate |
| 7 | 1 | 0 | SPLIT | 31 | 8:0 | yes | yes | 0.25 | 0.00193441 | 2.000 | near_tie_numerical_candidate |
| 8 | 4 | 0 | PAD | 44 | 11:2 | yes | yes | 0.25 | 0.00190997 | 1.000 | near_tie_numerical_candidate |
| 10 | 4 | 2 | PAD | 63 | 16:1 | yes | yes | 0.25 | 0.00183669 | 1.000 | near_tie_numerical_candidate |
| 11 | 4 | 3 | PAD | 91 | 28:0 | yes | yes | 0.5 | 0.00198971 | 1.000 | near_tie_numerical_candidate |
| 8 | 4 | 0 | SPLIT | 44 | 11:2 | yes | yes | 0.25 | 0.001928 | 1.000 | near_tie_numerical_candidate |
| 10 | 4 | 2 | SPLIT | 63 | 16:1 | yes | yes | 0.25 | 0.00184381 | 1.000 | near_tie_numerical_candidate |
| 11 | 4 | 3 | SPLIT | 19 | 6:1 | yes | yes | 0.40625 | 0.00230261 | 1.000 | near_tie_numerical_candidate |
| 12 | 4 | 0 | PAD | 23 | 8:1 | yes | yes | 0.1875 | 0.00182412 | 2.000 | near_tie_numerical_candidate |
| 14 | 4 | 2 | PAD | 8 | 1:3 | yes | yes | 0.25 | 0.00199755 | 1.000 | near_tie_numerical_candidate |
| 15 | 4 | 3 | PAD | 1 | 1:0 | yes | yes | 0.25 | 0.00184681 | 1.000 | near_tie_numerical_candidate |
| 13 | 4 | 1 | SPLIT | 15 | 3:4 | yes | yes | 0.25 | 0.00183919 | 1.000 | near_tie_numerical_candidate |
| 14 | 4 | 2 | SPLIT | 8 | 1:3 | yes | yes | 0.25 | 0.00199755 | 1.000 | near_tie_numerical_candidate |
| 15 | 4 | 3 | SPLIT | 1 | 1:0 | yes | yes | 0.25 | 0.00184681 | 1.000 | near_tie_numerical_candidate |
| 16 | 8 | 0 | PAD | 48 | 14:1 | yes | yes | 0.25 | 0.00181023 | 1.000 | near_tie_numerical_candidate |
| 17 | 8 | 1 | PAD | 8 | 1:3 | yes | yes | 0.25 | 0.00185538 | 1.000 | near_tie_numerical_candidate |
| 18 | 8 | 2 | PAD | 64 | 17:0 | yes | yes | 0.25 | 0.00183814 | 1.000 | near_tie_numerical_candidate |
| 19 | 8 | 3 | PAD | 72 | 25:0 | yes | yes | 0.4375 | 0.00181862 | 1.000 | near_tie_numerical_candidate |
| 20 | 8 | 4 | PAD | 38 | 13:2 | yes | yes | 0.25 | 0.00206901 | 1.000 | near_tie_numerical_candidate |
| 21 | 8 | 5 | PAD | 44 | 16:1 | yes | yes | 0.375 | 0.00220404 | 1.000 | near_tie_numerical_candidate |
| 22 | 8 | 6 | PAD | 81 | 28:0 | yes | yes | 0.5 | 0.00187466 | 1.000 | near_tie_numerical_candidate |
| 16 | 8 | 0 | SPLIT | 101 | 33:4 | yes | yes | 0.25 | 0.00198382 | 1.000 | near_tie_numerical_candidate |
| 20 | 8 | 4 | SPLIT | 40 | 14:1 | yes | yes | 0.25 | 0.00202722 | 2.000 | near_tie_numerical_candidate |
| 21 | 8 | 5 | SPLIT | 87 | 27:3 | yes | yes | 0.5 | 0.00212302 | 1.000 | near_tie_numerical_candidate |
| 22 | 8 | 6 | SPLIT | 47 | 13:0 | yes | yes | 0.25 | 0.00188676 | 1.000 | near_tie_numerical_candidate |
| 23 | 8 | 7 | SPLIT | 124 | 41:4 | yes | yes | 0.25 | 0.00175982 | 1.000 | near_tie_numerical_candidate |
| 24 | 8 | 0 | PAD | 39 | 13:0 | yes | yes | 0.285156 | 0.00212428 | 1.000 | near_tie_numerical_candidate |
| 25 | 8 | 1 | PAD | 49 | 18:4 | yes | yes | 0.25 | 0.00221105 | 1.000 | near_tie_numerical_candidate |
| 26 | 8 | 2 | PAD | 56 | 18:3 | yes | yes | 0.25 | 0.00181676 | 1.000 | near_tie_numerical_candidate |
| 29 | 8 | 5 | PAD | 74 | 23:2 | yes | yes | 0.25 | 0.00192755 | 1.000 | near_tie_numerical_candidate |
| 30 | 8 | 6 | PAD | 111 | 36:4 | yes | yes | 0.5 | 0.0018705 | 1.000 | near_tie_numerical_candidate |
| 31 | 8 | 7 | PAD | 26 | 13:0 | yes | yes | 0.25 | 0.00183961 | 1.000 | near_tie_numerical_candidate |
| 25 | 8 | 1 | SPLIT | 15 | 7:3 | yes | yes | 0.25 | 0.00206245 | 1.000 | near_tie_numerical_candidate |
| 26 | 8 | 2 | SPLIT | 5 | 1:4 | yes | yes | 0.25 | 0.00202226 | 1.000 | near_tie_numerical_candidate |
| 28 | 8 | 4 | SPLIT | 23 | 5:3 | yes | yes | 0.25 | 0.00187147 | 1.000 | near_tie_numerical_candidate |
| 29 | 8 | 5 | SPLIT | 69 | 21:0 | yes | yes | 0.25 | 0.00195627 | 1.000 | near_tie_numerical_candidate |
| 30 | 8 | 6 | SPLIT | 65 | 23:1 | yes | yes | 0.273438 | 0.00203251 | 1.000 | near_tie_numerical_candidate |

Mismatch records: 47
Near-tie numerical candidates: 47
Records requiring review: 0
Structural evidence failures: 0

A completed collector is not itself a correctness pass; review every record not classified as a near-tie numerical candidate.
