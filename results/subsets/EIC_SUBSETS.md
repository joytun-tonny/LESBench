# Item sets for the four-setting comparison

From the inputs only (answerability_v2.json). All items: 1409.

| Set | abstention | change_detection | change_explanation | stale_claim_verification | state_lookup | total |
|---|---|---|---|---|---|---|
| eic_all | 65 | 108 | 176 | 487 | 466 | 1302 |
| text_complete | 65 | 77 | 138 | 340 | 347 | 967 |
| inputs_complete | 39 | 51 | 111 | 198 | 246 | 645 |

| Set | review1 | review2 | review3 | review4 | review5 | review6 | review7 | review8 | review9 | review10 |
|---|---|---|---|---|---|---|---|---|---|---|
| eic_all | 351 | 110 | 110 | 245 | 135 | 87 | 96 | 23 | 0 | 145 |
| text_complete | 290 | 73 | 84 | 198 | 131 | 70 | 55 | 1 | 0 | 65 |
| inputs_complete | 242 | 16 | 67 | 133 | 90 | 35 | 40 | 1 | 0 | 21 |

Why text_complete items are not inputs_complete (an item can have several reasons):

- no outcome data in excerpt of: 176
- item needs versions outside the hop: 63
- prior version has no rated row: 44
- study list not derivable (narrative SoF row without a pooled analysis): 36
- target version has no SoF row (not visible in the inputs): 26
