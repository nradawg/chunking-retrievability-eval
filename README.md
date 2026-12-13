# chunking-retrievability-eval

Score chunking configs by whether the gold answer spans stay retrievable, measured on character ranges instead of chunk ids.

```ts
import { compareChunkings, winnerOf } from 'chunking-retrievability-eval';

const comparison = compareChunkings(
  {
    corpus: { offsetUnit: 'utf16', documents: [{ id: 'faq', length: 1000 }] },
    gold: { offsetUnit: 'utf16', items: [{ queryId: 'q1', spans: [{ docId: 'faq', start: 480, end: 520 }] }] },
    candidates: [
      { chunking: fixed500, run: run500 },
      { chunking: fixed250, run: run250 },
    ],
  },
  {
    cutoff: { type: 'charBudget', budget: 600, onOverflow: 'stop' },
    spanAggregation: 'micro',
    coverageThreshold: 1,
    metric: 'meanCoverage',
    minMargin: 0.02,
  },
);

comparison.verdict; // 'ranked' or 'refused'
winnerOf(comparison); // 'fixed-250', or throws when the comparison refused
```

Zero runtime dependencies. Node 18 or newer.

## The number that goes up is not always the number you think

Chunk id recall at k is the standard measurement. Label each gold answer with the chunk it lives in, retrieve, count how many gold chunk ids show up in the top k. It takes four lines and it cannot compare two chunkings.

Change the chunk size and every id in the index is replaced. A run over 500 character chunks and a run over 250 character chunks share no vocabulary at all, so the two recall numbers are not two measurements of one quantity, they are one measurement each of two different quantities. Recall went up is then compatible with nothing at all having improved.

Two concrete leaks follow from that.

**The gold chunk label throws away partial coverage.** A 40 character answer sitting across offset 500 is split by both chunkings. Labelling it needs a rule, and the rule everybody writes is the chunk with the largest overlap, ties to the earlier chunk. Now both chunkings report recall of 1.0 at k=1, and both are actually delivering half the answer:

```
gold answer          [480 ................ 520]
fixed-500       [0 ......... 500)[500 ......... 1000)
fixed-250   [0..250)[250..500)[500..750)[750..1000)
```

`test/evaluate.test.ts` runs exactly this. The naive metric returns 1.0 for both. `evaluate` returns `meanCoverage` of 0.5 for both, plus `interiorBoundaries: 1` and `minChunks: 2`, which say why: no single chunk in either chunking contains the answer, so k=1 could never have delivered it.

**k is not a fixed amount of text either.** At k=2 both chunkings deliver the whole span and tie at 1.0. They tie because the 500 character chunker was handed 1000 characters of context and the 250 character chunker was handed 500. Give both the same 600 character budget and the tie disappears: the coarse chunking gets 0.5, the fine one gets 1.0.

That second failure is why `compareChunkings` refuses to rank on a `rank` cutoff when the candidates deliver very different amounts of text. The refusal names both numbers and tells you to use a `charBudget` cutoff instead.

## Everything is a measure on a set of characters

The core is interval algebra in document coordinates. Document coordinates do not change when the chunker changes, so numbers computed in them stay comparable.

For each query, the admitted chunks are turned into a normalized set of ranges per document. Coverage of a gold span is the measure of the intersection over the length of the span. A span split across two chunks where one was retrieved is 0.5, which is neither retrieved nor missed and is reported as neither.

Merging touching ranges is not cosmetic. `[0, 500)` and `[500, 1000)` deliver an unbroken run of text, so they collapse into one interval before anything is counted. Without that, `fragments` would report a gold span as cut in two when nothing was cut, and every adjacent pair of chunks would look like a boundary problem.

Alongside coverage, each span carries the parts of the story a single ratio hides:

- `fragments`: how many separate pieces of the span arrived.
- `minChunks` and `interiorBoundaries`: properties of the chunking alone, with no run involved. `minChunks` is the floor on k for full delivery of that span.
- `unreachableChars`: gold characters that no chunk in the chunking contains. A chunker that strips headers or normalizes whitespace can silently delete answer text, and those characters are missing at every k, forever. This is the ceiling under the ceiling.
- `ceilingCoverage`: what the entire ranked list would deliver with the cutoff removed. The gap between `meanCoverage` and `ceilingMeanCoverage` separates a cutoff problem from a retrieval problem.
- `firstCoveredRank` and `fullyCoveredRank`: how deep you have to go before the first and last gold characters arrive.

## Cost is charged on chunks, credit is given on the union

A sliding window chunker emits chunks that share text. When two of them are retrieved, the model reads the overlapping sentence twice and the prompt pays for both copies. But reading a sentence twice does not retrieve it twice.

So the two sides use different arithmetic on purpose. `deliveredChars` sums raw chunk lengths, and that is what a `charBudget` cutoff is spent against. Coverage is computed on the union of the admitted ranges. `duplicateChars` is the difference, and it is the amount of budget that overlap consumed without buying anything.

This is why a chunking has to declare `overlap: 'none' | 'allowed'`, and why a chunking that declares `'none'` and then emits overlapping chunks is refused. The declaration changes the score, so it is checked rather than inferred.

The same asymmetry is what stops a degenerate chunker from winning. One chunk per document scores 1.0 coverage on everything. It also reports `meanPrecisionChars` of 0.04 on the example above, and it exhausts any realistic budget after one document.

## Bring your own chunker and retriever

`evaluate` and `compareChunkings` score ranges and ranked ids, and building those by hand is where a comparison goes quietly wrong. Change the chunk size and the index, the ranking, and every id change with it, so each chunker needs its own run. `evaluateChunkers` does that loop: every chunker splits the same text, the retriever indexes that chunker's chunks and answers the same queries, and the result goes through `compareChunkings` with every refusal intact.

```ts
import { evaluateChunkers, lexicalRetriever } from 'chunking-retrievability-eval';

const { comparison } = await evaluateChunkers(
  {
    documents: [{ id: 'handbook', text: handbook }],
    queries: [
      {
        queryId: 'refunds',
        query: 'how many days until refunds are issued',
        spans: [{ docId: 'handbook', text: 'within 14 days of a return request' }],
      },
    ],
    chunkers: [
      { id: 'sentences', overlap: 'none', split: (text) => mySentenceSplitter(text) },
      { id: 'fixed-70', overlap: 'none', split: (text) => text.match(/[\s\S]{1,70}/g) ?? [] },
    ],
    retriever: lexicalRetriever(),
  },
  {
    cutoff: { type: 'charBudget', budget: 70, onOverflow: 'stop' },
    spanAggregation: 'micro',
    coverageThreshold: 1,
    metric: 'meanCoverage',
    minMargin: 0.05,
  },
);
```

Everything is a plain function.

- A chunker's `split` returns `{ start, end }` ranges, or strings. Most splitters only return text, so strings are located in the document in order. A piece that is not in the document verbatim is refused with `harness_chunk_not_found` rather than given a guessed range: a splitter that collapsed whitespace or prepended a header is delivering text the gold offsets do not describe.
- A retriever is `(chunks, chunkerId) => search`, where `search(query, queryId)` returns chunk ids best first. Either may be async. It is called once per chunker, so embeddings are computed once per chunking and not once per query. Each chunk arrives as `{ id, docId, start, end, text }`.
- Gold spans are offsets, or `{ docId, text }` quotes. A quote has to occur exactly once in the document. Zero occurrences and two occurrences are both refused, because neither says which characters are the evidence.

`lexicalRetriever()` is a dependency free BM25 so the comparison runs before an embedding model is wired in. It is a baseline for checking the harness and the gold set, not the retriever to draw conclusions from.

`buildCandidates` is the same thing without the scoring. It returns `{ corpus, gold, candidates }` as plain data, which is exactly the input of `compareChunkings`, so the runs can be written to JSON once and scored again under another cutoff without repeating the retrieval.

`examples/compare-chunkers.mjs` is the snippet above, complete and runnable:

```bash
npm run build && node examples/compare-chunkers.mjs
```

```
verdict: ranked
chunker      coverage  iou    precision  wholeSpans  chars
sentences    1.000     0.543  0.543      1.000       53
fixed-70     0.688     0.269  0.271      0.667       70
```

## Scoring recorded runs in CI

Retrieval is the slow step and usually the one that needs credentials. Scoring needs neither. Record the runs once, keep the JSON, and gate on the score:

```ts
import { writeFileSync } from 'node:fs';
import { buildCandidates } from 'chunking-retrievability-eval';

const recorded = await buildCandidates({ documents, queries, chunkers, retriever });
writeFileSync('runs.json', JSON.stringify({ ...recorded, options }));
```

```bash
npx chunking-retrievability-eval runs.json   # or pipe the JSON to stdin
```

The output is one JSON document with `verdict`, `ranking`, `refusal`, and for each chunker its `score`, `summary`, and `leakage` report. Add `"detail": true` to the input for the per query results.

The exit code is 0 when the comparison ranked, 2 when it refused to rank, and 1 when the input could not be scored. Refused and broken are kept apart on purpose: a refusal is a finding about the comparison, and a gate that reads it as a crash will be retried until it goes away. `compareJson(text)` is the same thing as a pure function, returning `{ exitCode, output }`.

## Intersection over union

Coverage is a recall. It cannot see padding, and `meanPrecisionChars` cannot see what was missed. `iouChars` on each query and `meanIouChars` on the summary put both in one number: covered gold characters over `deliveredChars + goldChars - covered`. It falls when gold text is missed and it falls when the delivery is padded, so retrieving more cannot raise it.

The delivery side is charged at raw chunk lengths, the same way the budget is, so text delivered twice by overlapping chunks is paid for twice here as well. Pass `metric: 'meanIouChars'` to rank on it. It separates chunkers that tie at full coverage, which is the common case once the budget is generous.

## Annotation leakage

The subtler failure is in the gold set rather than in the metric.

If the answer spans were produced by taking whatever the current chunker emitted and calling that the evidence, then that chunker splits zero gold spans, delivers every one of them whole at rank one, and scores at its ceiling by construction. Every alternative chunker scores below it. The comparison then measures how the annotation was produced, and it looks exactly like a chunking result.

`detectLeakage` looks for three signatures:

1. `derivedFrom` on the gold set naming this chunking. Self declared, and cheap to honor.
2. Gold spans whose range is exactly equal to some chunk's range.
3. Gold spans whose start and end both land on chunk boundaries.

The third one has to be normalized or it is useless. A chunker with 100 small chunks has 100 boundaries, so gold spans land on them by accident and a raw alignment count would flag every fine grained chunker as the annotation source. So the observed count is divided by what boundary density alone predicts: a start offset can be any of the document's positions, an end offset likewise, and the chance both land on boundaries is the product of the two densities. What is reported is the ratio of observed to expected.

In the tests, a chunker with a boundary every 10 characters and gold spans that all begin and end on multiples of 10 comes out at 100 times chance and is flagged. The same chunker, against gold spans offset by 3, comes out below chance and is cleared.

When a suspect is in contention, `compareChunkings` returns `verdict: 'refused'` and `ranking: null`. Being in contention, not just leading, is the test: a suspect that ties for first is still winning by construction and the tie would be broken by something as arbitrary as the id. A suspect that loses by more than `minMargin` does not trigger a refusal, because leakage can only inflate the chunker it came from.

The evaluations are still on the returned object either way. Only the claim that the top entry is the better chunker is withheld, and `winnerOf` throws rather than reading past the refusal.

## What it refuses to guess

There are no defaults for the choices that change the answer.

- `spanAggregation` has to be `'all'`, `'any'`, or `'micro'`. A query with several gold spans can need every one of them, need any one of them, or be scored as a character weighted total. On the same run those give 0, 1, and 0.909.
- `coverageThreshold` has to be in `(0, 1]`. Zero would count a span as retrieved with not one character delivered.
- `onOverflow` lives inside the `charBudget` cutoff, so it is structurally impossible to ask for a budget without saying whether the packer stops at the first chunk that does not fit or skips it and keeps filling.
- `minMargin` on a comparison has no default. A lead smaller than the difference you would defend is not a result.
- `offsetUnit` is declared on the corpus, the chunking, and the gold set, and all three must agree. A Python annotator counts code points, a JavaScript chunker counts UTF-16 code units, and the same span is a different range in each.

Beyond those, the module refuses input whose score would be misleading rather than wrong looking: a run whose `chunkingId` does not match the chunking it is being scored against, a ranked list naming chunks that do not exist, a repeated chunk in one ranked list, a gold query missing from the run (add an empty ranked list to mean the retriever returned nothing), overlapping gold spans within a query, a zero length gold span, and a document that carries gold spans but got no chunks.

## Known limitations

**Fragments are counted in document coordinates, not in prompt order.** Two adjacent chunks merge into one fragment because the text they deliver is unbroken in the document. Whether your packer actually concatenates them in document order, and whether it puts anything between them, is outside what this module can see. If your packer reorders chunks, treat `fragments` as a lower bound on what the model experiences.

**The chance baseline for endpoint alignment assumes offsets are uniform over the document.** Real answer spans cluster at sentence and paragraph starts, and a chunker that splits on those same features will align with them for honest reasons. The ratio is a screening signal that tells you which gold set to look at, not a proof of provenance. `derivedFrom` is the reliable input, and it depends on you setting it.

**Coverage says nothing about whether the delivered text is readable.** A gold span delivered complete but with the surrounding sentence cut off mid clause scores 1.0 here. Chunk boundary quality inside the retrieved window is a different measurement.

**`deliveredChars` is characters, not tokens.** Character budgets are comparable across chunkings, which is the property that matters here, but they are only a proxy for what a tokenizer will charge. If you need a token budget, convert the budget yourself using your tokenizer's characters per token on your corpus, and be aware the ratio moves with language and with markup density.

**`evaluate` and `compareChunkings` treat runs as fixed.** Changing the chunk size changes the embeddings, the index, and therefore the ranking, and those two functions score whatever ranking you hand them. `evaluateChunkers` re-runs your retriever per chunker for that reason. What it measures is then the chunker and the retriever together, and a different retriever can reverse the ranking.

**String chunks are located by search.** With `overlap: 'allowed'` and highly repetitive text, a string piece can match earlier than the position the splitter cut it from. Return `{ start, end }` ranges when the splitter knows them.

## Test

```bash
npm install
npm test   # 147 tests: span algebra, straddled answers, budgets, leakage, refusals, harness, JSON
```

## License

MIT
