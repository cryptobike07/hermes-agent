// @vitest-environment node
import { afterEach, expect, test, vi } from 'vitest'

import {
  type FixtureFrame,
  type FixtureSocket,
  listen,
  publicUrl,
  readyFrame,
  reply,
  shut
} from '../test/ws-gateway-fixture'

import { HermesGateway } from './client'
import { USER_STOP } from './pending-stops'

// A person's Stop through the real client against a fixture owner: bound to the run it was clicked
// on, and resent after a real socket loss only to that same run.
type InterruptReply = 'drain' | 'hang' | 'ok' | 'stale'

const INTERRUPT_REPLIES: Record<InterruptReply, (socket: FixtureSocket, frame: FixtureFrame) => void> = {
  drain: (socket, frame) =>
    socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, error: { code: 4009, message: 'draining', data: { reason: 'runtime_draining' } } })),
  hang: () => undefined,
  ok: (socket, frame) => reply(socket, frame, { ok: true }),
  stale: (socket, frame) =>
    socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, error: { code: 4009, message: 'stale', data: { reason: 'stale_generation' } } }))
}

async function owner() {
  const server = await listen()
  const frames: FixtureFrame[] = []
  const sockets: FixtureSocket[] = []
  // `profileName`: the socket is dialed for a named launch profile, which only the attach reveals.
  const state = { generation: 3, running: true, interrupt: 'ok' as InterruptReply, profileName: '' }

  server.on('connection', (socket: FixtureSocket) => {
    sockets.push(socket)
    socket.on('message', bytes => {
      const frame = JSON.parse(bytes.toString())
      frames.push(frame)

      if (frame.method === 'session.interrupt') {
        return INTERRUPT_REPLIES[state.interrupt](socket, frame)
      }

      reply(socket, frame, frame.method === 'session.resume'
        ? {
            session_id: frame.params.session_id,
            stored_session_id: frame.params.session_id,
            revision: 1,
            execution_generation: state.generation,
            running: state.running,
            messages: [],
            prompts: [],
            ...(state.profileName ? { info: { profile_name: state.profileName } } : {})
          }
        : {})
    })
    socket.send(readyFrame())
  })

  const port = (server.address() as { port: number }).port

  return {
    server,
    state,
    interrupts: () => frames.filter(frame => frame.method === 'session.interrupt').map(frame => frame.params),
    nativeUrl: `ws://127.0.0.1:${port}/api/ws?native_dial=fixture&ticket=one-use`,
    publicUrl: publicUrl(server),
    // Drops the client's socket from the owner side, as a lost connection does.
    async drop(client: HermesGateway) {
      const closed = new Promise<void>(resolve => client.onState(next => { if (next === 'closed') { resolve() } }))
      sockets.at(-1)!.terminate()
      await closed
    }
  }
}

const userStop = (params: Record<string, unknown>) => ({ ...params, [USER_STOP]: true })

// The owner answers frames of one socket in order: this reply proves every earlier frame arrived.
const barrier = (client: HermesGateway) => client.request('session.resume', { session_id: 'barrier' })

afterEach(() => {
  vi.restoreAllMocks()
})

test('a Stop clicked while a dial is still negotiating keeps the run it was clicked on, not the one the attach finds', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.publicUrl)
    await client.request('session.resume', { session_id: 's' })
    await fixture.drop(client)

    // The redial's readiness is not settled yet when the Stop is clicked; its attach then sees a newer run.
    fixture.state.generation = 4
    fixture.state.interrupt = 'stale'
    const redial = client.connect(fixture.publicUrl)
    const stop = client.request('session.interrupt', userStop({ session_id: 's' }))
    await redial

    await expect(stop).rejects.toThrow()
    expect(fixture.interrupts()).toEqual([{ session_id: 's', execution_generation: 3 }])
  } finally {
    await shut(client, fixture.server)
  }
})

test('a Stop refused while the owner drains is resent once after a reconnect to the same running run', async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's', hold_queue: true }))).rejects.toThrow()
    await fixture.drop(client)

    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    // A second attach of the same run finds the Stop already sent (or in flight): no third frame.
    await client.request('session.resume', { session_id: 's' })
    await barrier(client)

    expect(fixture.interrupts()).toEqual([
      { session_id: 's', execution_generation: 3, hold_queue: true },
      { session_id: 's', execution_generation: 3, hold_queue: true }
    ])
    await vi.waitFor(() => expect(warn).toHaveBeenCalledWith(expect.stringContaining('generation 3): accepted')))
  } finally {
    await shut(client, fixture.server)
  }
})

test('a buffered Stop is dropped when the reconnect finds a newer run', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's' }))).rejects.toThrow()
    await fixture.drop(client)

    fixture.state.generation = 4
    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await barrier(client)

    expect(fixture.interrupts()).toHaveLength(1)
  } finally {
    await shut(client, fixture.server)
  }
})

test('Retry after a reconnect sends one Stop: the attach it triggers does not also resend the buffered one', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's' }))).rejects.toThrow()
    await fixture.drop(client)

    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.interrupt', userStop({ session_id: 's' }))

    expect(fixture.interrupts()).toEqual([
      { session_id: 's', execution_generation: 3 },
      { session_id: 's', execution_generation: 3 }
    ])
  } finally {
    await shut(client, fixture.server)
  }
})

test('Retry that cannot bind after a redial (a named launch profile) still sends one Stop, not the buffered one too', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    fixture.state.profileName = 'work'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's' }))).rejects.toThrow()
    await fixture.drop(client)

    // The redial forgets the route to `work` until an attach re-learns it, so Retry finds no cached generation.
    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.interrupt', userStop({ session_id: 's' }))

    expect(fixture.interrupts()).toEqual([
      { session_id: 's', profile: 'work', execution_generation: 3 },
      { session_id: 's', profile: 'work', execution_generation: 3 }
    ])
  } finally {
    await shut(client, fixture.server)
  }
})

test("the app's transport retry of a Stop keeps the run the click captured, not the one the reconnect found", async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await fixture.drop(client)

    // Clicked while the socket is down; useGatewayRequest re-sends these same params after the reconnect.
    const params = userStop({ session_id: 's' })
    await expect(client.request('session.interrupt', params)).rejects.toThrow()

    fixture.state.generation = 4
    fixture.state.interrupt = 'stale'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await expect(client.request('session.interrupt', params)).rejects.toThrow()

    expect(fixture.interrupts()).toEqual([{ session_id: 's', execution_generation: 3 }])
  } finally {
    await shut(client, fixture.server)
  }
})

test('a buffered Stop resent after the person resumed its held queue does not hold the queue again', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', userStop({ session_id: 's', hold_queue: true }))).rejects.toThrow()
    await fixture.drop(client)

    // Resume needs an attach on the new socket; that attach resends the buffered Stop first.
    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('prompt.resume_queue', { session_id: 's' })
    await barrier(client)

    expect(fixture.interrupts()).toEqual([
      { session_id: 's', execution_generation: 3, hold_queue: true },
      { session_id: 's', execution_generation: 3 }
    ])
  } finally {
    await shut(client, fixture.server)
  }
})

test('an interrupt that is not a person\'s Stop (a delete, a rewind, /stop, a bot round) is never resent', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'drain'
    await expect(client.request('session.interrupt', { session_id: 's' })).rejects.toThrow()
    await fixture.drop(client)

    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await barrier(client)

    expect(fixture.interrupts()).toEqual([{ session_id: 's', execution_generation: 3 }])
  } finally {
    await shut(client, fixture.server)
  }
})

test('a Stop still in flight when the client closes is not resent after the next dial', async () => {
  const fixture = await owner()
  const client = new HermesGateway()

  try {
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    fixture.state.interrupt = 'hang'
    const stop = client.request('session.interrupt', userStop({ session_id: 's' }))
    await vi.waitFor(() => expect(fixture.interrupts()).toHaveLength(1))
    client.close()
    await expect(stop).rejects.toThrow()

    fixture.state.interrupt = 'ok'
    await client.connect(fixture.nativeUrl)
    await client.request('session.resume', { session_id: 's' })
    await barrier(client)

    expect(fixture.interrupts()).toHaveLength(1)
  } finally {
    await shut(client, fixture.server)
  }
})
