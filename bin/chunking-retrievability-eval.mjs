#!/usr/bin/env node
// Score a recorded comparison. Reads JSON from a file or stdin, writes JSON to
// stdout. Exit code 0: ranked. 2: refused to rank. 1: input could not be scored.
import { readFileSync } from 'node:fs';
import { compareJson } from '../dist/index.js';

const arg = process.argv[2];
if (arg === '--help' || arg === '-h') {
  process.stdout.write(
    'usage: chunking-retrievability-eval [file.json | -]\n\n' +
      'Reads { corpus, gold, candidates, options } as JSON from the file, or from stdin when no\n' +
      'file is given, and prints the comparison as JSON. Add "detail": true for per query results.\n' +
      'Exit code 0 means ranked, 2 means the comparison refused to rank, 1 means bad input.\n',
  );
} else {
  let outcome;
  try {
    outcome = compareJson(readFileSync(arg === undefined || arg === '-' ? 0 : arg, 'utf8'));
  } catch (error) {
    const message = `Could not read the input: ${error instanceof Error ? error.message : String(error)}`;
    outcome = { exitCode: 1, output: JSON.stringify({ error: { code: 'input_unreadable', message } }, null, 2) };
  }
  process.stdout.write(`${outcome.output}\n`);
  process.exitCode = outcome.exitCode;
}
