import { GatewayTransportError } from '@hermes/shared'
import { describe, expect, test } from 'vitest'

import { type BoundPendingStop, isTransientStopFailure, PendingStopBuffer } from './pending-stops'

const dropped = new GatewayTransportError('no_reply', 'no reply')

function stop(buffer: PendingStopBuffer, sessionId: string, profile: string, generation: number): BoundPendingStop {
  const params = { session_id: sessionId, execution_generation: generation }

  return { sessionId, profile, executionGeneration: generation, params, era: buffer.era }
}

// A Stop sent and failed on transport: what HermesGateway.request does for a bound Stop.
function failed(buffer: PendingStopBuffer, bound: BoundPendingStop): BoundPendingStop {
  buffer.begin(bound)
  buffer.remember(bound)

  return bound
}

describe('PendingStopBuffer: a Stop bound to the run it was clicked on', () => {
  test('claims a buffered Stop only when reconnected to the exact same running generation and profile', () => {
    const buffer = new PendingStopBuffer()
    const bound = failed(buffer, stop(buffer, 'sess-1', 'alpha', 7))

    // Different profile with same session ID and generation must never claim alpha's Stop.
    expect(buffer.claimForSnapshot('sess-1', 'beta', { execution_generation: 7, running: true })).toBeNull()
    expect(buffer.has('sess-1', 'alpha')).toBe(true)

    const claimed = buffer.claimForSnapshot('sess-1', 'alpha', { execution_generation: 7, running: true })
    expect(claimed).toBe(bound)
    expect(buffer.claimForSnapshot('sess-1', 'alpha', { execution_generation: 7, running: true })).toBeNull()

    // Another transient drop keeps the Stop buffered for the next reconnect.
    buffer.finishDelivery(claimed!, dropped)
    expect(buffer.has('sess-1', 'alpha')).toBe(true)
    const reclaimed = buffer.claimForSnapshot('sess-1', 'alpha', { execution_generation: 7, running: true })
    expect(reclaimed).toBe(bound)

    buffer.finishDelivery(reclaimed!)
    expect(buffer.has('sess-1', 'alpha')).toBe(false)
  })

  test('discards a buffered Stop when reconnect shows a newer generation or non-running session', () => {
    const buffer = new PendingStopBuffer()
    failed(buffer, stop(buffer, 'sess-1', 'default', 3))
    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 4, running: true })).toBeNull()
    expect(buffer.has('sess-1', 'default')).toBe(false)

    failed(buffer, stop(buffer, 'sess-2', 'default', 5))
    expect(buffer.claimForSnapshot('sess-2', 'default', { execution_generation: 5, running: false })).toBeNull()
    expect(buffer.has('sess-2', 'default')).toBe(false)
  })

  test('a Stop bound before clear() stays unbuffered when its failure arrives afterwards', () => {
    const buffer = new PendingStopBuffer()
    const bound = stop(buffer, 'sess-1', 'default', 3)

    buffer.begin(bound)
    buffer.clear()
    buffer.remember(bound)

    expect(buffer.has('sess-1', 'default')).toBe(false)
  })

  test("an older Stop's late failure does not replace the newer Stop buffered for the session", () => {
    const buffer = new PendingStopBuffer()
    const older = stop(buffer, 'sess-1', 'default', 3)
    const newer = stop(buffer, 'sess-1', 'default', 4)

    buffer.begin(older)
    failed(buffer, newer)
    buffer.remember(older)

    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 4, running: true })).toBe(newer)
  })

  test("a superseded resend settling late does not release the newer Stop's claim", () => {
    const buffer = new PendingStopBuffer()
    const first = failed(buffer, stop(buffer, 'sess-1', 'default', 3))
    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBe(first)

    const retry = failed(buffer, stop(buffer, 'sess-1', 'default', 3))
    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBe(retry)
    buffer.finishDelivery(first, dropped)

    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })).toBeNull()
  })

  test('a Stop that could not bind supersedes the session\'s buffered Stop under every profile', () => {
    const buffer = new PendingStopBuffer()
    failed(buffer, stop(buffer, 'sess-1', 'work', 3))
    failed(buffer, stop(buffer, 'sess-2', 'work', 3))

    buffer.forgetSession('sess-1')

    expect(buffer.has('sess-1', 'work')).toBe(false)
    expect(buffer.has('sess-2', 'work')).toBe(true)
  })

  test('resuming the queue a Stop held keeps the Stop buffered but drops its hold from the resend', () => {
    const buffer = new PendingStopBuffer()
    const bound = stop(buffer, 'sess-1', 'default', 3)
    bound.params = { ...bound.params, hold_queue: true }
    failed(buffer, bound)

    buffer.releaseHold('sess-1')

    expect(buffer.claimForSnapshot('sess-1', 'default', { execution_generation: 3, running: true })?.params).toEqual({
      session_id: 'sess-1',
      execution_generation: 3
    })
  })

  test('classifies transport errors and runtime_draining as transient, and other refusals as terminal', () => {
    expect(isTransientStopFailure(new GatewayTransportError('no_reply', 'no reply'))).toBe(true)
    expect(isTransientStopFailure(new GatewayTransportError('connection_changed', 'reconnecting'))).toBe(true)
    expect(isTransientStopFailure({ data: { reason: 'runtime_draining' } })).toBe(true)
    expect(isTransientStopFailure({ data: { reason: 'stale_generation' } })).toBe(false)
    expect(isTransientStopFailure({ data: { reason: 'not_found' } })).toBe(false)
    expect(isTransientStopFailure(new Error('generic'))).toBe(false)
  })
})
