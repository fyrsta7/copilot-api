import { getGlobalDispatcher, type Dispatcher } from "undici"

export interface TimeoutDispatcherOptions {
  bodyTimeout: number
  headersTimeout: number
}

const UNDICI_DEFAULT_TIMEOUT_MS = 300_000
const UNDICI_TIMEOUT_BUFFER_MS = 5_000

/**
 * Keep Undici's socket-level timeouts slightly above the lifecycle timers so
 * long-running streams are never prematurely killed by Undici's 300s default
 * and structured Upstream*TimeoutError exceptions fire cleanly first.
 */
export const resolveUndiciTransportTimeouts = (options: {
  headersTimeoutMs: number
  streamInactivityTimeoutMs: number
}): TimeoutDispatcherOptions => ({
  headersTimeout:
    Math.max(options.headersTimeoutMs, UNDICI_DEFAULT_TIMEOUT_MS)
    + UNDICI_TIMEOUT_BUFFER_MS,
  bodyTimeout:
    Math.max(options.streamInactivityTimeoutMs, UNDICI_DEFAULT_TIMEOUT_MS)
    + UNDICI_TIMEOUT_BUFFER_MS,
})

/**
 * Node's global fetch keeps Undici's shorter default headers/body timeouts.
 * Wrap the global dispatcher so long-running requests (e.g. image
 * generation) get an explicit cap.
 */
export const createTimeoutDispatcher = (
  timeoutMsOrOptions: number | TimeoutDispatcherOptions,
): Dispatcher => {
  const { bodyTimeout, headersTimeout } =
    typeof timeoutMsOrOptions === "number" ?
      { bodyTimeout: timeoutMsOrOptions, headersTimeout: timeoutMsOrOptions }
    : timeoutMsOrOptions

  return {
    dispatch(
      options: Dispatcher.DispatchOptions,
      handler: Dispatcher.DispatchHandler,
    ) {
      return getGlobalDispatcher().dispatch(
        {
          ...options,
          bodyTimeout,
          headersTimeout,
        },
        handler,
      )
    },
  } as Dispatcher
}
