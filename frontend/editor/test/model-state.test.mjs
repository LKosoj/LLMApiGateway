import assert from 'node:assert/strict';
import test from 'node:test';
import {averageAttemptTime} from '../src/fallback.mjs';

test('attempt time uses only the chosen pair and weights hourly averages', () => {
    const rows = [
        {provider: 'p', model: 'a', avg_duration_ms: 100, attempts: 1},
        {provider: 'p', model: 'a', avg_duration_ms: 200, attempts: 3},
        {provider: 'p', model: 'b', avg_duration_ms: 0, attempts: 1},
    ];
    assert.equal(averageAttemptTime(rows, 'p', 'a'), 175);
    assert.equal(averageAttemptTime(rows, 'p', 'b'), 0);
    assert.equal(averageAttemptTime(rows, 'p', 'missing'), null);
    assert.equal(averageAttemptTime(null, 'p', 'a'), null);
});
