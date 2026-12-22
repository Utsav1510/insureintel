# InsureIntel AI evaluation set

36 questions over 3 public Australian insurance Product Disclosure Statements (PDS), each with the page the answer is on.

## The PDFs

| File name used in questions | Insurer and product | Version | Pages | Source |
|---|---|---|---|---|
| aami_comprehensive_car_pds.pdf | AAMI Comprehensive Car Insurance PDS | For new policies from 23 Nov 2026 (prepared 25 Feb 2026) | 52 | https://www.aami.com.au/assets/documents/aami/motor/car/aami-comprehensive-car-insurance-pds.pdf (linked from aami.com.au/policy-documents/comprehensive-car-insurance) |
| nrma_home_pds.pdf | NRMA Insurance Home Insurance PDS and Policy Booklet (Insurance Australia Limited) | NRMAHOMPDS REV2, prepared 10 Sep 2023 | 36 | https://www.nrma.com.au/documents/home/pds |
| covermore_travel_pds_2025-10-15.pdf | Cover-More Travel Insurance combined FSG and PDS (insurer Zurich Australian Insurance Limited) | Effective 15 Oct 2025 | 56 | https://www.covermore.com.au/sites/cmau/files/2026-05/Cover_More_Australia_Product_Disclosure_Statement_15_October_2025.pdf |

The PDFs belong to the insurers, so they are not in this repo. Download each one from its source link above and save it in `eval/` under the name below. The results were measured on exactly these files:

| Save as | Pages | Size | SHA-256 |
|---|---|---|---|
| `aami_comprehensive_car_pds.pdf` | 52 | 2,272,027 bytes | `64929e4e3f94a9a59f020f9e0f3d5fbdf6d60b762df99839bbd95fd6c6776393` |
| `NRma.pdf` | 35 | 528,963 bytes | `91a0d6fdab8496768fc5f387abfcbb1aeb6d61bdfaf4f8ba9d404332abd61ad4` |
| `Cover_More_Australia_Product_Disclosure_Statement_15_October_2025.pdf` | 56 | 926,877 bytes | `6a76ab3cd692d154389f9f5f6938cec3e7aa62ecd9add172747afc22c658da83` |

Check a download with `shasum -a 256 eval/*.pdf`. Insurers replace these files, and a different edition can move answers to other pages. On 22 December 2026 the Cover-More link served a file of the same size as this one. The AAMI link served a much smaller file (285,850 bytes), and the NRMA link refused an automated check, so open it in a browser.

NRMA also publishes a Supplementary PDS (Feb 2025) that can change some terms. The expected answers here come from the main PDS only, which is what the RAG app will see.

## Files

- `questions.csv` / `questions.json`: id, pdf_file, type, question, expected_answer, answer_pages
- Types: `lookup` (17), `table` (13, answer sits in a table), `multi_page` (2, answer spans two pages), `not_in_doc` (4, the right answer is that the PDF doesn't say)

## Page numbers

`answer_pages` are 1-based PDF page numbers (page 1 = cover), as a PDF viewer shows them. Every one was checked on screen in the PDF itself. LangChain's PyPDFLoader stores 0-based `page` metadata, so subtract 1 when comparing.

For AAMI and Cover-More the printed page numbers match. NRMA prints "Page X of 35" while the file has 36 pages, so go by the PDF page number, not the printed one.

## How to use it

1. Ingest the three PDFs into ChromaDB as the app normally does.
2. For each question, record the retrieved chunks (with page metadata) and the answer.
3. Retrieval: hit rate@k = share of questions where any of the top k chunks comes from a page in `answer_pages` (same file). Also track MRR.
4. Answers: score faithfulness and answer correctness against `expected_answer` (for example with RAGAS).
5. `not_in_doc` questions pass only if the app says the document doesn't answer it (or points to where the PDS says to look) instead of inventing a figure.
6. Run once as a baseline, change one thing (chunk size, overlap, reranker, table parsing), run again, and compare.
