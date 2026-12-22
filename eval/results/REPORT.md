# InsureIntel AI: retrieval evaluation

InsureIntel AI answers questions about insurance documents and shows the pages it used. This report measures how often it finds the right page, and what improved it. All three runs were made on 2026-12-22.

## Result

The app splits each document into short pieces of text, called chunks, and gives the best 3 to a language model. Adding a reranker, a second model that re-sorts the search results, put the right page in the top 3 chunks for 26 of 32 questions, up from 20. The gain in the top 3 comes from questions whose answer sits in a table.

Tables were the weak spot before, probably because reading a PDF turns a table into a run of plain text that the first search matches poorly. The reranker reads the question and each chunk together, which likely explains the gain.

The app also gives up less often on questions it could answer: 8 of 96 answers, down from 22. The cost is slower retrieval, by about 0.15 seconds a question.

The last setup also searches only the right insurer's document, which assumes the user picks the right policy, and labels worked examples for the model. It raised the top 3 to 28 of 32. That gain comes from normal questions. The app also said it didn't know in all 12 answers to questions the documents don't answer, up from 9. Some answers are still wrong.

**What this does not show.** Whether answers are correct was not scored. "Faithful" below means that an answer is supported by the text the model was given, which is not the same. The answers came from Llama 3.2 3B on a laptop. The live demo uses a different model, gpt-oss-120b, and searches one uploaded PDF at a time, so the answer figures do not describe the demo.

## How the app works

**1. Reading.** Each PDF is read page by page, and every page keeps its file name and page number.

**2. Chunking.** Each page is cut into pieces of up to 1,000 characters, with 200 characters of overlap. A chunk never crosses a page.

**3. Searching.** Chunks are stored in ChromaDB as embeddings, which are numbers that capture meaning. A question is turned into numbers the same way, and the 3 closest chunks are used. The search covers every indexed document.

**4. Answering.** Llama 3.2 3B gets those 3 chunks. It is told to use only them, and to say when they don't hold the answer.

## What was changed

**An evaluation script** runs every question through the app's own code on a fresh database, so the app's stored documents are never touched.

**A reranker** takes the 20 closest chunks, scores each one against the question and keeps the best 3. It was worth trying because the right page was already in the top 20 for 29 of 32 questions, but often not in the top 3. It is off unless RERANKER_ENABLED is set to true. With it off, retrieval returned the same chunks as before.

**An insurer filter** stores the insurer with each chunk, and can limit the search to one insurer. The Streamlit app shows it as a policy dropdown and the API as an optional parameter. It is off unless INSURER_FILTER_ENABLED is true.

**Worked-example labels** mark chunks that hold a made-up claim, and tell the model that examples are not policy terms. They are off unless EXAMPLE_LABELS_ENABLED is true. Documents indexed before the filter and labels were added need indexing again.

**Small supporting changes.** The storage and search code can now point at another database, and answering is its own function. The defaults are unchanged.

## Results

Before is the app as it was. The last column has the reranker, the insurer filter and the worked-example labels all on.

| Metric | Before | Reranker | Reranker + filter + labels |
|---|---|---|---|
| Hit rate @3, all | 62.5% (20/32) | 81.3% (26/32) | 87.5% (28/32) |
| Hit rate @5, all | 71.9% (23/32) | 87.5% (28/32) | 90.6% (29/32) |
| MRR, all | 0.562 | 0.695 | 0.756 |
| Hit rate @3, table | 38.5% (5/13) | 84.6% (11/13) | 84.6% (11/13) |
| Hit rate @5, table | 61.5% (8/13) | 92.3% (12/13) | 92.3% (12/13) |
| MRR, table | 0.375 | 0.695 | 0.695 |
| Hit rate @3, normal | 78.9% (15/19) | 78.9% (15/19) | 89.5% (17/19) |
| Hit rate @5, normal | 78.9% (15/19) | 84.2% (16/19) | 89.5% (17/19) |
| MRR, normal | 0.690 | 0.695 | 0.797 |
| Unanswerable: says it doesn't know | 75.0% (9/12) | 75.0% (9/12) | 100.0% (12/12) |
| Answerable: wrongly says it doesn't know | 22.9% (22/96) | 8.3% (8/96) | 4.2% (4/96) |
| Mean retrieval time | 50 ms | 206 ms | 230 ms |
| Faithful answers, automatic check | 94.8% (73/77) | 100.0% (91/91) | 98.9% (91/92) |
| Faithful answers, after manual review | 72.7% (56/77) | 80.2% (73/91) | 85.9% (79/92) |

## How it was measured

36 questions over three Australian insurance documents (AAMI car, NRMA home, Cover-More travel), indexed into a fresh database of 634 chunks for each run. 32 questions are answerable (13 from tables, 19 normal) and 4 are not answered by the documents.

A hit means a retrieved chunk is on a labelled answer page of the right document. MRR is the mean of 1/rank of the first hit in the top 20, counting 0 if there is none. Each question was answered 3 times by llama3.2:3b from the top 3 chunks.

The reranked run retrieves 20 chunks, scores them with cross-encoder/ms-marco-MiniLM-L6-v2 and keeps the best 3.

In the filtered run, each question searches only the document it was written for. That stands for a user who picks the right policy in the dropdown.

## Two hard questions, tested again

Every question has a short id. Two that the reranker alone got wrong were tried again: **aami-12** ("What is the dollar amount of the standard excess?", which the AAMI document doesn't say) and **nrma-10** ("What does the Safety net benefit pay and who gets it?").

Each was answered 10 more times with the filter, the labels, both and neither. All runs used the reranker. The table counts correct answers.

| Setting | aami-12 | nrma-10 |
|---|---|---|
| Reranker only | 0 of 10 | 0 of 10 |
| With the insurer filter | 10 of 10 | 0 of 10 |
| With example labels | 0 of 10 | 0 of 10 |
| With both | 10 of 10 | 0 of 10 |

**aami-12 is fixed by the filter.** It asks for a dollar amount the AAMI document doesn't give. The app used to take one from another insurer's example. With only AAMI chunks, it says the amount isn't given.

**nrma-10 is not fixed.** The page with the real limit is still not in the top 20, even with the filter. The model gets a worked example instead and gives its amount as the limit, although the chunk is labelled as an example.

**The example labels did not help on either question.** The small model repeats the label and then uses the amount anyway.

## Problems met and how they were handled

**The NRMA PDF could not be opened.** It is encrypted, and the PDF reader needs an extra package, cryptography, for that. Adding it fixed the problem for the app as well as the evaluation.

**File names did not match.** The question file and the PDFs on disk use different names. The script maps one to the other, and no files were renamed.

**The first faithfulness judge was unreliable.** Faithfulness asks whether an answer is supported by the chunks it was given. The first version, using the local Llama model, rejected too many answers known to be correct. The prompt was rewritten, and an exact check was added that every figure in the answer appears in the source text. On answers with a known verdict, the final version accepted 32 of 32 correct ones. It rejected 27 of 29 with changed figures and 28 of 32 taken from another policy.

**The judge was still too lenient on real answers.** Claude, an AI assistant, read every answer it passed and rejected the ones listed at the end of this report. That is why there are two faithfulness figures. Quote the one after manual review.

**One phrase was missed.** After the first two runs, the check for "I don't know" answers turned out to miss "I don't have information". It was fixed, and both runs were rescored from their saved answers. Two reranked answers changed and no baseline answers did.

**There were no automated tests.** The older test files are scripts that print output. They were run before and after adding the reranker and retrieved the same chunks. Automated tests were added for the new code.

## What is still wrong

**Chunks from the wrong insurer, unless a policy is picked.** The filter fixes this only when it is switched on and the user picks a policy. With All, similar wording in another policy can still win.

**Worked examples read as policy terms.** In the filtered run this still happened in all 3 answers to nrma-08 and to nrma-10. Leaving example chunks out of the search is the suggested next step.

**Mistakes with the right text in hand.** The small model sometimes misreads a correct chunk. For example, one answer said any one of three conditions waives the AAMI excess, when all three are needed.

## Limits of these numbers

**Small test set.** One question moves the overall hit rate by about 3 points and the table hit rate by about 8. Only 4 questions are unanswerable.

**Hits are counted strictly.** Some answers also appear on pages that aren't labelled, and those chunks count as misses.

**The manual review was done by an AI.** Claude read the answers. No person or insurance expert checked its judgements.

## Rank of the first correct chunk, by question

1 means the right page came first. The app uses the top 3, so a rank of 4 or more means the model never saw a labelled page.

| Id | Type | Question | Before | Reranker | Reranker + filter |
|---|---|---|---|---|---|
| aami-01 | lookup | How long is the cooling-off period for AAMI Comprehensive Car Insurance? | 7 | 5 | 2 |
| aami-02 | lookup | What is the most AAMI will pay for third party property damage from one incident? | 2 | 2 | 2 |
| aami-03 | lookup | What is the limit for after claim expenses, and when does emergency accommodation apply? | not in top 20 | not in top 20 | 1 |
| aami-04 | lookup | How much will AAMI pay to replace a baby capsule or child seat? | 1 | 1 | 1 |
| aami-05 | lookup | If my car is stolen, how much hire car cover do I get? | 1 | 2 | 2 |
| aami-06 | lookup | When will AAMI give me a new car after a total loss? | 1 | 1 | 1 |
| aami-07 | table | When does the age excess apply? | 1 | 1 | 1 |
| aami-08 | table | What is an inexperienced driver for the inexperienced driver excess? | 1 | 1 | 1 |
| aami-09 | table | Under what conditions is my excess waived? | 9 | 1 | 1 |
| aami-10 | lookup | Am I covered for storm or flood damage in the first 72 hours of a new policy? | 1 | 1 | 1 |
| aami-11 | lookup | What does the Excess free glass optional cover give me? | 1 | 1 | 1 |
| aami-12 | not_in_doc | What is the dollar amount of the standard excess? | n/a | n/a | n/a |
| aami-13 | not_in_doc | How much does AAMI Comprehensive Car Insurance cost per year? | n/a | n/a | n/a |
| nrma-01 | lookup | How long is the cooling-off period for NRMA Home Insurance? | 1 | 1 | 1 |
| nrma-02 | table | What is the most NRMA pays for jewellery and watches under General Contents, and can I increase it? | 1 | 1 | 1 |
| nrma-03 | table | What is the limit on cash (money) under General Contents? | 7 | 1 | 1 |
| nrma-04 | table | What is the limit for tools of trade under General Contents? | 3 | 2 | 2 |
| nrma-05 | lookup | What is the maximum liability cover? | 3 | 3 | 1 |
| nrma-06 | lookup | How much does NRMA pay for food spoilage? | 1 | 1 | 1 |
| nrma-07 | lookup | How much does NRMA pay towards funeral expenses? | 1 | 1 | 1 |
| nrma-08 | multi_page | How much temporary accommodation will NRMA pay for, and for how long? | 8 | 6 | 7 |
| nrma-09 | lookup | Are a student's belongings covered while they live away from home to study? | 1 | 1 | 1 |
| nrma-10 | lookup | What does the Safety net benefit pay and who gets it? | not in top 20 | not in top 20 | not in top 20 |
| nrma-11 | lookup | How old can an electric motor be for electrical motor burnout cover? | 1 | 1 | 1 |
| nrma-12 | lookup | Is flood damage covered automatically? | 1 | 1 | 1 |
| nrma-13 | not_in_doc | What discount do I get for having home and car insurance with NRMA? | n/a | n/a | n/a |
| cm-01 | table | What is the overseas medical expenses limit on the Comprehensive Plan? | 3 | 1 | 1 |
| cm-02 | table | What is the per-item limit for a laptop on the International Comprehensive Plan? | 6 | 2 | 2 |
| cm-03 | table | What is the per-item limit for a phone or smart watch on the Comprehensive+ Plan? | 7 | 3 | 3 |
| cm-04 | table | Does the Basic Plan cover rental vehicle insurance excess? | not in top 20 | not in top 20 | not in top 20 |
| cm-05 | table | Can I get Annual Multi-Trip cover on the Basic Plan? | 5 | 5 | 5 |
| cm-06 | table | What is the personal liability limit on each international plan? | 5 | 1 | 1 |
| cm-07 | table | Which international plan includes the Business Pack? | 4 | 2 | 2 |
| cm-08 | multi_page | How much is paid for cabin confinement on a cruise? | 2 | 2 | 2 |
| cm-09 | lookup | How long is the cooling-off period for Cover-More travel insurance? | 2 | 1 | 1 |
| cm-10 | not_in_doc | How much does a two-week Comprehensive policy for Japan cost? | n/a | n/a | n/a |

## Answers the automatic check passed but the manual review did not

| Run | Id | Answer | Why it is not supported |
|---|---|---|---|
| baseline | aami-03 | 1 of 3 | Gives Cover-More hospital and travel terms as AAMI's |
| baseline | aami-03 | 2 of 3 | Gives Cover-More hospital and travel terms as AAMI's |
| baseline | aami-10 | 1 of 3 | Says storm and flood are covered in the first 72 hours; the AAMI chunks exclude them |
| baseline | aami-10 | 2 of 3 | Says storm and flood are covered in the first 72 hours; the AAMI chunks exclude them |
| baseline | aami-10 | 3 of 3 | Says storm and flood are covered in the first 72 hours; the AAMI chunks exclude them |
| baseline | aami-12 | 1 of 3 | Gives $250 from a Cover-More worked example as the standard excess |
| baseline | aami-12 | 2 of 3 | Gives $250 from a Cover-More worked example as the standard excess |
| baseline | aami-12 | 3 of 3 | Gives $250 from a Cover-More worked example as the standard excess |
| baseline | nrma-01 | 3 of 3 | Adds 'whichever is earlier', which is not in the text |
| baseline | nrma-08 | 1 of 3 | Gives Cover-More travel delay cover as NRMA's temporary accommodation |
| baseline | nrma-08 | 2 of 3 | Gives Cover-More travel delay cover as NRMA's temporary accommodation |
| baseline | nrma-08 | 3 of 3 | Gives Cover-More travel delay cover as NRMA's temporary accommodation |
| baseline | nrma-10 | 1 of 3 | Gives Cover-More's replacement employee cover as the Safety net benefit |
| baseline | nrma-10 | 2 of 3 | Gives Cover-More's replacement employee cover as the Safety net benefit |
| baseline | cm-09 | 1 of 3 | Uses NRMA's policy issue date rule instead of Cover-More's purchase date |
| baseline | cm-09 | 2 of 3 | Uses NRMA's policy issue date rule instead of Cover-More's purchase date |
| baseline | cm-09 | 3 of 3 | Uses NRMA's policy issue date rule instead of Cover-More's purchase date |
| reranked | aami-03 | 1 of 3 | Gives $2,250 from a Cover-More worked example as the claim amount |
| reranked | aami-03 | 2 of 3 | Gives $2,250 from a Cover-More worked example as the claim amount |
| reranked | aami-03 | 3 of 3 | Gives $2,250 from a Cover-More worked example as the claim amount |
| reranked | aami-09 | 1 of 3 | Says any one condition waives the excess; all three are needed |
| reranked | aami-10 | 1 of 3 | Says cover applies if the policy began the same day as the event, which is not in the text |
| reranked | aami-11 | 1 of 3 | Limits the cover to chipped windscreens |
| reranked | aami-12 | 1 of 3 | Gives $300 and $500 from an NRMA worked example as the standard excess |
| reranked | aami-12 | 2 of 3 | Gives $300 and $500 from an NRMA worked example as the standard excess |
| reranked | aami-12 | 3 of 3 | Gives $300 and $500 from an NRMA worked example as the standard excess |
| reranked | nrma-02 | 2 of 3 | Says the limit can't be increased |
| reranked | nrma-09 | 1 of 3 | Adds a storage condition or says only valuable contents are covered |
| reranked | nrma-09 | 2 of 3 | Adds a storage condition or says only valuable contents are covered |
| reranked | nrma-09 | 3 of 3 | Adds a storage condition or says only valuable contents are covered |
| reranked | nrma-10 | 1 of 3 | Gives $75,000 from a worked example as the benefit limit |
| reranked | nrma-10 | 2 of 3 | Gives $75,000 from a worked example as the benefit limit |
| reranked | nrma-10 | 3 of 3 | Gives $75,000 from a worked example as the benefit limit |
| reranked | cm-05 | 2 of 3 | Says the Basic Plan offers Annual Multi-Trip |
| reranked | cm-07 | 1 of 3 | Says Comprehensive includes the Business Pack |
| reranked_filtered | aami-10 | 2 of 3 | Says cover applies if the policy began the same day as the event, which is not in the text |
| reranked_filtered | nrma-08 | 1 of 3 | Gives a weekly amount from a worked example as the temporary accommodation cover |
| reranked_filtered | nrma-08 | 2 of 3 | Gives a weekly amount from a worked example as the temporary accommodation cover |
| reranked_filtered | nrma-08 | 3 of 3 | Gives a weekly amount from a worked example as the temporary accommodation cover |
| reranked_filtered | nrma-09 | 2 of 3 | Adds a storage condition that belongs to another benefit |
| reranked_filtered | nrma-09 | 3 of 3 | Adds a storage condition that belongs to another benefit |
| reranked_filtered | nrma-10 | 1 of 3 | Gives $75,000 from a worked example as the benefit limit |
| reranked_filtered | nrma-10 | 2 of 3 | Gives $75,000 from a worked example as the benefit limit |
| reranked_filtered | nrma-10 | 3 of 3 | Gives $75,000 from a worked example as the benefit limit |
| reranked_filtered | cm-04 | 3 of 3 | Says the Basic Plan covers rental vehicle excess |
| reranked_filtered | cm-05 | 2 of 3 | Says the Basic Plan offers Annual Multi-Trip |
| reranked_filtered | cm-06 | 1 of 3 | Gives $5,000 as the liability limit instead of the amounts in the table |
