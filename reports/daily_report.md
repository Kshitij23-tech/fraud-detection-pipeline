# Daily Fraud Scoring Report

- **Input file:** `data/incoming/incoming_transactions.csv`
- **Model:** `random_forest`
- **Decision threshold:** `0.4630`
- **Scoring runtime:** `0.056s`
- **Rows scored:** 20,000
- **Rows flagged:** 311 (1.55%)
- **Total amount flagged:** 412,618,349.55

## Ground-Truth Check (`isFraud` present)

- **Real frauds in batch:** 311
- **Real frauds caught (TP):** 311
- **Missed frauds (FN):** 0
- **False alerts (FP):** 0
- **Batch precision:** 1.0000
- **Batch recall:** 1.0000

## Top 10 Riskiest Transactions

| step | type | amount | nameOrig | nameDest | risk_score | is_flagged | isFraud |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 735 | CASH_OUT | 123,146.28 | C981071931 | C64963279 | 1.0000 | 1 | 1 |
| 732 | CASH_OUT | 249,365.63 | C1261928380 | C1342636720 | 1.0000 | 1 | 1 |
| 736 | CASH_OUT | 274,799.58 | C1263652542 | C1406817938 | 1.0000 | 1 | 1 |
| 723 | CASH_OUT | 138,373.64 | C1089852110 | C1848640378 | 1.0000 | 1 | 1 |
| 650 | CASH_OUT | 71,666.93 | C1927136049 | C267842927 | 1.0000 | 1 | 1 |
| 731 | CASH_OUT | 31,887.18 | C30896720 | C1159359491 | 1.0000 | 1 | 1 |
| 731 | CASH_OUT | 219,275.19 | C1950153528 | C1184845365 | 1.0000 | 1 | 1 |
| 731 | CASH_OUT | 147,186.94 | C1225675649 | C1599626479 | 1.0000 | 1 | 1 |
| 650 | CASH_OUT | 50,523.78 | C1711085884 | C1148781766 | 1.0000 | 1 | 1 |
| 653 | CASH_OUT | 128,440.40 | C1893109609 | C1681867891 | 1.0000 | 1 | 1 |
