import { GatewayTransportError } from '@hermes/shared'

import { canonicalSessionKey } from './canonical-protocol'

/**
 * Marks the `session.interrupt` params of a person's Stop (the chat's and a tile's `cancelRun`). Only
 * those are bound to the clicked run and buffered across a reconnect: a delete, a rewind's
 * interrupt-first, `/stop` or a bot round keeps the send-time fence and is never replayed. A symbol key
 * never reaches the wire (JSON ignores it) yet survives the routing layers' `{ ...params }` spreads.
 */
export const USER_STOP: unique symbol = Symbol('hermes.userStop')

/**
 * Kept only in memory while the client stays open: never persisted to disk, never replayed onto a
 * newer execution generation or an already-finished run, and never used for approvals or clarify answers.
 */
export interface BoundPendingStop {
  sessionId: string
  profile: string
  executionGeneration: number
  // The routed `session.interrupt` params, fenced to `executionGeneration`, that a resend sends.
  params: Record<string, unknown>
  // The buffer's era at bind time: a Stop rejected by the client's own close() stays unbuffered.
  era: number
}

/** The fence fields of an attach snapshot (`session.resume` / `create` / `activate`). */
export interface AttachSnapshotFence {
  execution_generation?: unknown
  running?: unknown
}

export function isTransientStopFailure(error: unknown): boolean {
  if (error instanceof GatewayTransportError) {
    return true
  }

  const reason = (error as { data?: { reason?: unknown } } | null | undefined)?.data?.reason

  return reason === 'runtime_draining'
}

const keyOf = (stop: BoundPendingStop) => canonicalSessionKey(stop.sessionId, stop.profile)

export class PendingStopBuffer {
  private readonly pending = new Map<string, BoundPendingStop>()
  // The newest Stop sent per session: an older attempt's late failure must not replace it.
  private readonly latest = new Map<string, BoundPendingStop>()
  // Per Stop, not per session: a superseded resend settling late cannot release a newer one's claim.
  private readonly inFlight = new Set<BoundPendingStop>()
  private currentEra = 0

  get era(): number {
    return this.currentEra
  }

  /** A new Stop supersedes the one buffered for its session, so the attach it may trigger sends only it. */
  begin(stop: BoundPendingStop): void {
    const key = keyOf(stop)

    this.pending.delete(key)
    this.latest.set(key, stop)
  }

  remember(stop: BoundPendingStop): void {
    const key = keyOf(stop)

    if (stop.era === this.currentEra && this.latest.get(key) === stop) {
      this.pending.set(key, stop)
    }
  }

  /** A Stop that could not bind supersedes every Stop of the session, under whichever profile it bound. */
  forgetSession(sessionId: unknown): void {
    for (const [key, stop] of this.latest) {
      if (stop.sessionId === sessionId) {
        this.latest.delete(key)
        this.pending.delete(key)
      }
    }
  }

  /** The person resumed the queue a Stop held: a later resend of that Stop must not hold it again. */
  releaseHold(sessionId: unknown): void {
    for (const stop of this.latest.values()) {
      if (stop.sessionId === sessionId && 'hold_queue' in stop.params) {
        const params = { ...stop.params }
        delete params.hold_queue
        stop.params = params
      }
    }
  }

  /**
   * Returns the bound Stop to send ONLY when the snapshot proves the exact same execution generation
   * is still running (and no delivery is already in flight for it). Any other snapshot (a different
   * generation or a non-running session) discards the Stop so it can never hit a later turn.
   */
  claimForSnapshot(sessionId: string, profile: unknown, snapshot: AttachSnapshotFence): BoundPendingStop | null {
    const key = canonicalSessionKey(sessionId, profile)
    const entry = this.pending.get(key)

    if (!entry) {
      return null
    }

    if (snapshot.execution_generation !== entry.executionGeneration || snapshot.running !== true) {
      this.pending.delete(key)

      return null
    }

    if (this.inFlight.has(entry)) {
      return null
    }

    this.inFlight.add(entry)

    return entry
  }

  /** A resend that failed on transport or while draining stays buffered; any other outcome settles its run. */
  finishDelivery(stop: BoundPendingStop, error?: unknown): void {
    const key = keyOf(stop)

    this.inFlight.delete(stop)

    if (!isTransientStopFailure(error) && this.pending.get(key)?.executionGeneration === stop.executionGeneration) {
      this.pending.delete(key)
    }
  }

  has(sessionId: string, profile?: unknown): boolean {
    return this.pending.has(canonicalSessionKey(sessionId, profile))
  }

  clear(): void {
    this.currentEra += 1
    this.pending.clear()
    this.latest.clear()
    this.inFlight.clear()
  }
}
