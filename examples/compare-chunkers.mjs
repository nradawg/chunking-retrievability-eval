// Compare two chunkers on the same documents, queries, and retriever.
//
//   npm run build && node examples/compare-chunkers.mjs
//
// Swap `lexicalRetriever()` for your own function to use a real index: it
// receives one chunker's chunks (id, docId, start, end, text) and returns a
// search function from query text to ranked chunk ids.

import { evaluateChunkers, lexicalRetriever } from '../dist/index.js';

const handbook = [
  'Refunds are issued within 14 days of a return request.',
  'Shipping is free on orders above 50 dollars.',
  'Support is open from 9am to 5pm on weekdays.',
  'Passwords must be rotated every 90 days by all staff.',
  'Invoices are sent on the first business day of each month.',
  'Accounts are locked after five failed login attempts.',
].join(' ');

/** Sentence splitter that reports ranges. */
function sentences(text) {
  const out = [];
  for (const match of text.matchAll(/[^.]+\.\s*/g)) {
    out.push({ start: match.index, end: match.index + match[0].trimEnd().length });
  }
  return out;
}

/** Fixed size splitter that only returns strings, like most splitters do. */
function fixed(size) {
  return (text) => {
    const out = [];
    for (let start = 0; start < text.length; start += size) out.push(text.slice(start, start + size));
    return out;
  };
}

const { comparison } = await evaluateChunkers(
  {
    documents: [{ id: 'handbook', text: handbook }],
    queries: [
      {
        queryId: 'refunds',
        query: 'how many days until refunds are issued',
        spans: [{ docId: 'handbook', text: 'within 14 days of a return request' }],
      },
      {
        queryId: 'passwords',
        query: 'how often must staff passwords be rotated',
        spans: [{ docId: 'handbook', text: 'rotated every 90 days' }],
      },
      {
        queryId: 'lockout',
        query: 'when are accounts locked',
        spans: [{ docId: 'handbook', text: 'after five failed login attempts' }],
      },
    ],
    chunkers: [
      { id: 'sentences', overlap: 'none', split: sentences },
      { id: 'fixed-70', overlap: 'none', split: fixed(70) },
    ],
    retriever: lexicalRetriever(),
  },
  {
    // The same 70 characters of context for both chunkers, not the same number of chunks.
    cutoff: { type: 'charBudget', budget: 70, onOverflow: 'stop' },
    spanAggregation: 'micro',
    coverageThreshold: 1,
    metric: 'meanCoverage',
    minMargin: 0.05,
  },
);

console.log(`verdict: ${comparison.verdict}`);
if (comparison.refusal !== null) console.log(comparison.refusal.message);
const rows = [
  ['chunker', 'coverage', 'iou', 'precision', 'wholeSpans', 'chars'],
  ...comparison.entries.map((entry) => [
    entry.chunkingId,
    entry.summary.meanCoverage.toFixed(3),
    entry.summary.meanIouChars.toFixed(3),
    entry.summary.meanPrecisionChars.toFixed(3),
    entry.summary.wholeSpanRate.toFixed(3),
    entry.summary.meanDeliveredChars.toFixed(0),
  ]),
];
const widths = [13, 10, 7, 11, 12, 5];
for (const row of rows) {
  console.log(row.map((cell, index) => cell.padEnd(widths[index] ?? 0)).join('').trimEnd());
}
